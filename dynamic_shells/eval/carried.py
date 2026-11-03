# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The carried TSDF of the paper (the "Carried TSDF" rows: AJ, Flipping, Flipped): a mesh that none of our losses acts
on, the TSDF of the first frame, carried through the video by the Gaussians. It measures how coherently neighbouring
Gaussians move, for any run, ours or trained without our mesh terms.

    python -m scripts.evaluate carried RUN [RUN ...] [--tsdf-from OTHER_RUN] [--name NAME] [--table OUT]
    python -m scripts.evaluate carried RUN [RUN ...] --mesh live           # only Flipped, of a stored mesh

1. TSDF (frame 0, the run's own foreground Gaussians): depth and alpha of the foreground Gaussians alone, rendered with
   the run's own renderer (depth at the transmittance crossing), from the input camera of frame 0 and 40 virtual
   cameras on a Fibonacci sphere around the foreground box looking at its centre (the input intrinsics, upsampled by
   the smallest integer at which a pixel at the centre is no larger than a voxel); a dense projective TSDF over the
   box of the rendered points, voxel = the median over every frame of the foreground box diagonal / 320, truncation 4
   voxels, unit weights, only pixels with alpha > 0.5; marched at 0 (scikit-image) on the cubes whose 8 corners were
   observed. Shape of Motion runs (the paper's iPhone and Kubric scenes).
2. Carry, Shape of Motion's motion rule for a surface point: each vertex v is skinned to its 16 nearest foreground
   Gaussians at frame 0, w_g = softmax over them of log(opacity_g) - 1/2 |R_g(0)^T (v - mu_g(0)) / s_g|^2, and
   v(t) = sum_g w_g (mu_g(t) + R_g(t) R_g(0)^T (v - mu_g(0))): the 3D counterpart of its alpha-composited tracks.
   Stored as a mesh with its vertices per frame, RUN/meshes/<NAME>.npz (`frame_verts`), so it is scored like every
   mesh: RUN/eval/mesh_<NAME>.json (`dynamic_shells/post/metrics.py`).
3. The cells: AJ (iPhone keypoints) or EPE (Kubric), with the mesh in the Gaussians' tracking protocol; Flipping =
   `temporal.flip_once_pct`, the share of faces whose normal reverses between two consecutive frames at least once;
   Flipped = the share of faces flipped against their 3-ring neighbourhood relative to frame 0 (`flipped`), mean over
   frames 1..T-1.
`--tsdf-from OTHER_RUN` carries OTHER_RUN's TSDF with RUN's Gaussians ("swapped": the same scene's TSDF of another run;
default NAME `carried_swapped`). `--mesh NAME` measures Flipped alone on a stored mesh's foreground faces (the table's
"Our mesh" row, with Flipping from its RUN/eval/mesh_<NAME>.json). Writes RUN/eval/paper_carried_<NAME>.json; the
frame-0 TSDF is kept as RUN/eval/carried_tsdf_t0.npz (dataset world).
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

FORMAT = "ds-paper-carried/1"
RES, TRUNC, ALPHA, VIEWS = 320.0, 4.0, 0.5, 40  # voxel = median fg box diagonal / RES; truncation (voxels)
K_NEAREST = 16
MAX_VOXELS = 120_000_000  # a frame whose box needs more gets a coarser voxel (recorded)
CHUNK = 8_000_000  # voxels projected at a time
NEAR = 0.01  # the renderer's near plane on Shape of Motion runs
GRADIENT = "descent"  # scikit-image's winding for an SDF positive outside: outward faces
RINGS = 3


# ------------------------------------------------------------------------------------------------ flipped faces
def flipped(V0: torch.Tensor, Vt: torch.Tensor, F: torch.Tensor, rings: int = RINGS) -> torch.Tensor:
    """(F,) bool: faces whose normal points against the area-weighted normal of their `rings`-ring neighbourhood at t
    while it agreed with it at frame 0."""
    def agree(V):
        n = torch.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]], dim=1).double()
        s = n.clone()
        idx = F.reshape(-1)
        for _ in range(rings):
            vn = torch.zeros(V.shape[0], 3, dtype=torch.float64, device=V.device)
            vn.index_add_(0, idx, s.repeat_interleave(3, 0))
            s = vn[F].sum(1)
        return (n * s).sum(1) > 0
    return agree(V0) & ~agree(Vt)


# ------------------------------------------------------------------------------------------------ cameras
def fibonacci_dirs(n: int) -> torch.Tensor:
    i = torch.arange(n, dtype=torch.float64) + 0.5
    phi = torch.acos(1 - 2 * i / n)
    theta = math.pi * (1 + 5 ** 0.5) * i
    return torch.stack([torch.cos(theta) * torch.sin(phi), torch.sin(theta) * torch.sin(phi), torch.cos(phi)], -1)


def look_at(eye: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """(4, 4) OpenCV w2c at `eye` looking at `target` (x right, y down, z forward; roll arbitrary)."""
    z = target - eye
    z = z / z.norm()
    tmp = torch.zeros(3, dtype=z.dtype)
    tmp[int(z.abs().argmin())] = 1.0
    x = torch.linalg.cross(z, tmp)
    x = x / x.norm()
    y = torch.linalg.cross(z, x)
    w2c = torch.eye(4, dtype=z.dtype)
    w2c[:3, :3] = torch.stack([x, y, z])
    w2c[:3, 3] = -w2c[:3, :3] @ eye
    return w2c


def virtual_w2cs(center, radius: float, K, wh, n: int, min_dist: float) -> tuple[list[torch.Tensor], float]:
    """`n` cameras on a sphere around (center, radius) at the distance that fits the sphere in K's narrowest half field
    of view (x 1.05), at least `radius + min_dist`."""
    K = torch.as_tensor(K, dtype=torch.float64).cpu()
    W, H = wh
    fx, fy, cx, cy = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
    half = math.atan(min(min(cx, W - cx) / fx, min(cy, H - cy) / fy))
    dist = max(radius / math.sin(half) * 1.05, radius + min_dist)
    c = torch.as_tensor(center, dtype=torch.float64).cpu()
    return [look_at(c + dist * d, c) for d in fibonacci_dirs(n)], dist


def backproject(depth, valid, w2c, K, stride: int = 1) -> torch.Tensor:
    """World points of the valid pixels (pixel centres at i + 0.5)."""
    v, u = torch.nonzero(valid[::stride, ::stride], as_tuple=True)
    v, u = v * stride, u * stride
    d = depth[v, u]
    x = ((u.float() + 0.5) - K[0, 2]) / K[0, 0] * d
    y = ((v.float() + 0.5) - K[1, 2]) / K[1, 1] * d
    pc = torch.stack([x, y, d], -1)
    R, t = w2c[:3, :3], w2c[:3, 3]
    return (pc - t) @ R  # R^T (pc - t)


def scaled(K, wh, s: int):
    """K and wh of the same camera upsampled `s` times (pixel centres at i + 0.5)."""
    K = K.clone()
    K[:2] *= s
    return K, (int(wh[0]) * s, int(wh[1]) * s)


# ------------------------------------------------------------------------------------------------ TSDF
class Tsdf:
    """Dense projective TSDF over [lo, lo + (dims - 1) voxel] (voxel centres at the lattice points)."""

    def __init__(self, lo, voxel: float, dims, trunc_vox: float, device):
        self.lo = torch.as_tensor(lo, dtype=torch.float32, device=device)
        self.voxel, self.dims = float(voxel), tuple(int(d) for d in dims)
        self.trunc = float(trunc_vox) * self.voxel
        self.tsdf = torch.ones(self.dims, dtype=torch.float32, device=device)
        self.weight = torch.zeros(self.dims, dtype=torch.float32, device=device)

    def points(self, start: int, stop: int) -> torch.Tensor:
        nx, ny, nz = self.dims
        i = torch.arange(start, stop, device=self.lo.device)
        ix, rem = i // (ny * nz), i % (ny * nz)
        iy, iz = rem // nz, rem % nz
        return self.lo + torch.stack([ix, iy, iz], -1).float() * self.voxel

    @torch.no_grad()
    def integrate(self, views) -> None:
        """`views`: [(depth (H, W) z, valid (H, W) bool, w2c (4, 4), K (3, 3))], all on the device."""
        tf, wf = self.tsdf.view(-1), self.weight.view(-1)
        n = tf.numel()
        for start in range(0, n, CHUNK):
            stop = min(n, start + CHUNK)
            p = self.points(start, stop)
            for depth, valid, w2c, K in views:
                H, W = depth.shape
                pc = p @ w2c[:3, :3].T + w2c[:3, 3]
                z = pc[:, 2]
                zc = z.clamp_min(1e-8)
                u = torch.floor(K[0, 0] * pc[:, 0] / zc + K[0, 2]).long()
                v = torch.floor(K[1, 1] * pc[:, 1] / zc + K[1, 2]).long()
                ok = (z > 1e-6) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
                idx = torch.nonzero(ok, as_tuple=True)[0]
                pix = v[idx] * W + u[idx]
                good = valid.reshape(-1)[pix]
                idx, pix = idx[good], pix[good]
                sdf = depth.reshape(-1)[pix] - z[idx]
                upd = sdf >= -self.trunc
                idx, s = idx[upd] + start, (sdf[upd] / self.trunc).clamp(max=1.0)
                w = wf[idx]
                tf[idx] = (tf[idx] * w + s) / (w + 1)
                wf[idx] = w + 1

    def march(self) -> tuple[np.ndarray, np.ndarray]:
        """(V, 3) float64 world verts, (F, 3) int32 faces at the 0 level, on the cubes whose 8 corners have weight."""
        verts, faces = march_volume(self.tsdf, self.weight)
        return verts * self.voxel + self.lo.double().cpu().numpy(), faces


def cube_mask(tsdf: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """(X-1, Y-1, Z-1) bool: cubes whose 8 corners have weight and that straddle 0 (cubes that do not produce no
    triangle in any marching-cubes table: the same mesh, fewer cubes visited)."""
    def corners(x, op):
        c = x[:-1, :-1, :-1].clone()
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    if dx or dy or dz:
                        c = op(c, x[dx:x.shape[0] - 1 + dx, dy:x.shape[1] - 1 + dy, dz:x.shape[2] - 1 + dz])
        return c

    c = corners(weight > 0, torch.logical_and)
    c &= corners(tsdf <= 0, torch.logical_or)
    c &= corners(tsdf >= 0, torch.logical_or)
    return c


def march_volume(tsdf: torch.Tensor, weight: torch.Tensor):
    """scikit-image marching cubes at 0 of a dense (X, Y, Z) volume on the cubes of `cube_mask`, in voxel units:
    (V, 3) float64 verts, (F, 3) int32 faces, unreferenced vertices dropped."""
    from skimage.measure import marching_cubes

    c = cube_mask(tsdf, weight)
    if not bool(c.any()):
        return np.zeros((0, 3)), np.zeros((0, 3), np.int32)
    mask = torch.zeros(tsdf.shape, dtype=torch.bool, device=tsdf.device)
    o = mask_offset()  # the lattice point scikit-image reads a cube's mask at: its lower (0) or upper (1) corner
    mask[o:mask.shape[0] - 1 + o, o:mask.shape[1] - 1 + o, o:mask.shape[2] - 1 + o] = c
    del c
    vol, m = tsdf.cpu().numpy(), mask.cpu().numpy()
    del mask
    try:
        verts, faces, _, _ = marching_cubes(vol, level=0.0, mask=m, gradient_direction=GRADIENT, allow_degenerate=False)
    except (ValueError, RuntimeError):  # no crossing at all
        return np.zeros((0, 3)), np.zeros((0, 3), np.int32)
    used = np.zeros(len(verts), bool)  # the vertices of masked cubes are kept: drop the unreferenced ones
    used[faces.ravel()] = True
    remap = np.cumsum(used) - 1
    return verts[used].astype(np.float64), remap[faces].astype(np.int32)


@functools.lru_cache(maxsize=1)
def mask_offset() -> int:
    """scikit-image's marching_cubes reads a cube's `mask` at one lattice point: 0 if its lower corner, 1 if its upper
    corner; probed on a sphere with the mask True on x < 8 only."""
    from skimage.measure import marching_cubes

    vol = np.fromfunction(lambda i, j, k: np.sqrt((i - 8) ** 2 + (j - 8) ** 2 + (k - 8) ** 2) - 5.3, (17, 17, 17))
    m = np.zeros(vol.shape, bool)
    m[:8] = True
    v, f, _, _ = marching_cubes(vol, 0.0, mask=m)
    top = int(np.floor(v[f].mean(1)[:, 0]).max())  # the last cube processed along x: lower x of its cell
    if top not in (6, 7):
        raise RuntimeError(f"scikit-image mask semantics unknown (last cube x {top})")
    return 7 - top


# ------------------------------------------------------------------------------------------------ the run
def check_som(view) -> int:
    if view.upstream != "som":
        raise ValueError(f"{view.path}: the carried TSDF renders a Shape of Motion run's foreground Gaussians")
    if getattr(view.model, "backend", None) is None:
        raise ValueError(f"{view.path}: not trained with our renderer (no transmittance-crossing depth)")
    return int(view.model.num_fg_gaussians)


@torch.no_grad()
def render_fg(view, cam, nfg: int):
    """(depth, alpha), (H, W) each: the foreground Gaussians (rows [0, nfg)) alone through the run's own renderer."""
    m = view.model
    keep = torch.zeros(m.num_gaussians, dtype=torch.bool, device=view.device)
    keep[:nfg] = True
    out = m.render(cam.t, cam.w2c[None], cam.K[None], cam.wh, return_depth=True, filter_mask=keep)
    return out["depth"][0, ..., 0], out["acc"][0, ..., 0]


@torch.no_grad()
def gauss_box(view, t: int, nfg: int, q: float = 0.002, min_opacity: float = 0.1):
    """Robust box (quantiles q, 1 - q) of the foreground Gaussians' centres at t with opacity above `min_opacity`."""
    from dynamic_shells.core.poses import pose_at

    means = pose_at(view.model, t, view.device)[0][:nfg].float()
    op = view.model.get_opacities_all().reshape(-1)[:nfg]
    sel = means[op > min_opacity] if int((op > min_opacity).sum()) > 100 else means
    sel = sel[::-(-len(sel) // 4_000_000)]
    lo, hi = torch.quantile(sel, q, dim=0), torch.quantile(sel, 1 - q, dim=0)
    return lo.double().cpu(), hi.double().cpu()


def base_voxel(view, nfg: int, res: float) -> tuple[float, list[float]]:
    diags = []
    for t in range(view.num_frames):
        lo, hi = gauss_box(view, t, nfg)
        diags.append(float((hi - lo).norm()))
    return float(np.median(diags)) / res, diags


def virtual_scale(view, voxel: float, diags: list[float], tol: float = 0.05) -> int:
    """The integer upsampling of the input intrinsics at which a virtual view's pixel at the foreground centre is no
    larger than a voxel (5 % tolerance), from the median foreground box over every frame."""
    cam = view.cameras("train", [0])[0][0]
    r = float(np.median(diags)) / 2
    _, dist = virtual_w2cs(torch.zeros(3), r, cam.K, cam.wh, 1, 2 * NEAR)
    return max(1, math.ceil(dist / float(cam.K[0, 0]) / voxel - tol))


def frame_views(view, t: int, nfg: int, n_virtual: int, vscale: int):
    """Every camera of frame t: the input ones, then the virtual ones."""
    from dynamic_shells.post.view import Cam

    cams = list(view.cameras("train", [t])[0])
    lo, hi = gauss_box(view, t, nfg)
    center, radius = (lo + hi) / 2, float((hi - lo).norm()) / 2
    K0, wh0 = scaled(cams[0].K, cams[0].wh, vscale)
    w2cs, _ = virtual_w2cs(center, radius, K0, wh0, n_virtual, 2 * NEAR)
    f32 = dict(device=view.device, dtype=torch.float32)
    return cams + [Cam(t, f"v{i:02d}", w.to(**f32), K0.to(**f32), wh0) for i, w in enumerate(w2cs)]


@torch.no_grad()
def tsdf_frame0(view, res: float = RES, trunc: float = TRUNC, alpha: float = ALPHA, n_virtual: int = VIEWS,
                max_voxels: int = MAX_VOXELS) -> tuple[np.ndarray, np.ndarray, dict]:
    """The frame-0 TSDF mesh of the module doc: ((V, 3) float64 run-frame verts, (F, 3) int32 faces, its settings)."""
    nfg = check_som(view)
    voxel, diags = base_voxel(view, nfg, res)
    vscale = virtual_scale(view, voxel, diags)
    views, pts = [], []
    for cam in frame_views(view, 0, nfg, n_virtual, vscale):
        depth, a = render_fg(view, cam, nfg)
        valid = (a > alpha) & (depth > 0)
        views.append((depth.float().contiguous(), valid, cam.w2c.float(), cam.K.float()))
        pts.append(backproject(depth, valid, cam.w2c.float(), cam.K.float(), stride=2))
    P = torch.cat(pts)
    if len(P) < 100:
        raise RuntimeError(f"{len(P)} foreground pixels over {len(views)} views")
    S = P[::-(-len(P) // 4_000_000)]  # deterministic subsample for the quantiles
    q_lo, q_hi = torch.quantile(S, 0.001, dim=0), torch.quantile(S, 0.999, dim=0)
    dq = float((q_hi - q_lo).norm())
    lo = torch.maximum(q_lo - 0.02 * dq, P.min(0).values)
    hi = torch.minimum(q_hi + 0.02 * dq, P.max(0).values)
    vox = voxel
    pad = (trunc + 2) * vox
    dims = torch.ceil((hi - lo + 2 * pad) / vox).long() + 1
    if max_voxels and int(dims.prod()) > max_voxels:  # a coarser voxel (recorded)
        vox = vox * (int(dims.prod()) / max_voxels) ** (1 / 3)
        pad = (trunc + 2) * vox
        dims = torch.ceil((hi - lo + 2 * pad) / vox).long() + 1
    del pts, P, S
    grid = Tsdf(lo - pad, vox, dims.tolist(), trunc, view.device)
    grid.integrate(views)
    del views
    verts, faces = grid.march()
    if len(faces) == 0:
        raise RuntimeError("empty TSDF mesh")
    info = {"res": res, "trunc_vox": trunc, "alpha": alpha, "views_virtual": n_virtual, "virtual_scale": vscale,
            "voxel_run": vox, "voxel_scaled": vox != voxel, "dims": dims.tolist(), "fg_gaussians": nfg,
            "verts": int(len(verts)), "faces": int(len(faces))}
    return verts, faces, info


def to_dataset(N: np.ndarray, x: np.ndarray) -> np.ndarray:
    """(V, 3) float32 in dataset world, x_dataset = N [x; 1] in float64."""
    return (x.astype(np.float64) @ N[:3, :3].T + N[:3, 3]).astype(np.float32)


@torch.no_grad()
def carry(view, v_dataset: np.ndarray, faces: np.ndarray, k: int = K_NEAREST, source: str = ""):
    """The carried mesh of the module doc (step 2): a MeshBinding with the vertices of every frame, the dataset-world
    surface `v_dataset` bound to `view`'s foreground Gaussians at frame 0; and the blend's statistics."""
    import roma
    from scipy.spatial import cKDTree

    from dynamic_shells.core.poses import mesh_pose_at
    from dynamic_shells.eval.protocol import run_to_dataset
    from dynamic_shells.milo.binding import MeshBinding

    dev = view.device
    model = view.model
    nfg = int(model.num_fg_gaussians)
    _, Ninv = run_to_dataset(view)
    v_run = v_dataset.astype(np.float64) @ Ninv[:3, :3].T + Ninv[:3, 3]
    V = len(v_run)
    m0, q0 = (a.double() for a in mesh_pose_at(model, 0, dev))
    mu0, R0 = m0[:nfg], roma.unitquat_to_rotmat(roma.quat_wxyz_to_xyzw(q0[:nfg]))
    op = model.get_opacities_all().reshape(-1)[:nfg].double().clamp_min(1e-12)
    sc = model.get_scales_all()[:nfg].double().clamp_min(1e-8)
    dist, idx = cKDTree(mu0.cpu().numpy()).query(v_run, k=k, workers=-1)
    idx = torch.as_tensor(idx.reshape(V, k), dtype=torch.long, device=dev)
    v = torch.as_tensor(v_run, device=dev)
    # local offsets x = R_g(0)^T (v - mu_g(0)); log-weights log o_g - 1/2 |x / s_g|^2, softmax over the k neighbours
    W = torch.empty(V, k, dtype=torch.float64, device=dev)
    X = torch.empty(V, k, 3, dtype=torch.float64, device=dev)
    for i in range(0, V, 65536):
        g = idx[i:i + 65536]
        x = torch.einsum("nkji,nkj->nki", R0[g], v[i:i + 65536, None, :] - mu0[g])
        X[i:i + 65536] = x
        W[i:i + 65536] = torch.softmax(op[g].log() - 0.5 * ((x / sc[g]) ** 2).sum(-1), dim=1)
    T = int(view.num_frames)
    FV = torch.empty(T, V, 3, dtype=torch.float32)
    for t in range(T):
        mt, qt = (a.double() for a in mesh_pose_at(model, t, dev))
        mut, Rt = mt[:nfg], roma.unitquat_to_rotmat(roma.quat_wxyz_to_xyzw(qt[:nfg]))
        out = torch.empty(V, 3, dtype=torch.float64, device=dev)
        for i in range(0, V, 65536):
            g = idx[i:i + 65536]
            p = mut[g] + torch.einsum("nkij,nkj->nki", Rt[g], X[i:i + 65536])
            out[i:i + 65536] = (W[i:i + 65536, :, None] * p).sum(1)
        FV[t] = out.float().cpu()
    # the binding's rule (two coincident pivots per vertex on its nearest Gaussian) only scaffolds the stored frames
    edge = torch.stack([torch.arange(V) * 2, torch.arange(V) * 2 + 1], 1)
    binding = MeshBinding(edge=edge, weight=torch.full((V,), 0.5), faces=torch.as_tensor(faces),
                          pivot_gauss=idx[:, 0].cpu().repeat_interleave(2),
                          pivot_offset=X[:, 0].float().cpu().repeat_interleave(2, dim=0), num_fg=nfg,
                          num_gauss=int(m0.shape[0]), frame_verts=FV,
                          meta={"step": int(view.step), "method": "carried",
                                "source": f"{source}, carried by the {k} nearest foreground Gaussians (opacity x kernel "
                                          "blend)"})
    stats = {"k": k, "w_max_median": float(W.max(1).values.median()),
             "w_eff_median": float((1 / (W ** 2).sum(1)).median()),
             "nn_dist_median_run": float(np.median(dist.reshape(V, k)[:, 0]))}
    return binding, stats


@torch.no_grad()
def flipped_share(verts_at, F: torch.Tensor, T: int, faces_mask: torch.Tensor | None = None) -> dict:
    """Flipped (`flipped`, relative to frame 0) per frame over `faces_mask` (default every face), and its mean over
    frames 1..T-1; plus the share of faces whose normal reverses between consecutive frames at least once."""
    V0 = verts_at(0).double()
    sel = torch.ones(F.shape[0], dtype=torch.bool, device=F.device) if faces_mask is None else faces_mask.to(F.device)
    n_prev, once, rows = None, torch.zeros(F.shape[0], dtype=torch.bool, device=F.device), []
    for t in range(T):
        Vt = verts_at(t).double()
        p = Vt[F]
        n = torch.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], dim=1)
        if n_prev is not None:
            once |= (n * n_prev).sum(1) < 0
        n_prev = n
        rows.append(float((flipped(V0, Vt, F) & sel).sum() / max(int(sel.sum()), 1)))
    return {"flipped_mean": float(np.mean(rows[1:] or [0])), "flipped_per_frame": rows,
            "flip_once_pct": 100 * float((once & sel).sum() / max(int(sel.sum()), 1)), "faces": int(sel.sum())}


def tsdf_of(run: Path, view, redo: bool = False) -> tuple[np.ndarray, np.ndarray, dict]:
    """RUN's frame-0 TSDF in dataset world (float32 verts, int32 faces), from RUN/eval/carried_tsdf_t0.npz or made."""
    from dynamic_shells.eval.protocol import run_to_dataset

    path = Path(run) / "eval" / "carried_tsdf_t0.npz"
    if path.is_file() and not redo:
        with np.load(path) as z:
            return z["verts"], z["faces"], json.loads(str(z["info"]))
    verts, faces, info = tsdf_frame0(view)
    v = to_dataset(run_to_dataset(view)[0], verts)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}")
    with open(tmp, "wb") as fh:
        np.savez(fh, verts=v, faces=faces, info=np.array(json.dumps(info)))
    tmp.replace(path)
    return v, faces, info


def cells(eval_doc: dict | None, flipped_doc: dict) -> dict:
    """The table's cells: AJ (percent) and EPE from the mesh's tracking, Flipping, Flipped (percent)."""
    track = (eval_doc or {}).get("tracking") or {}
    tmp = (eval_doc or {}).get("temporal") or {}
    aj = track.get("aj")
    return {"aj": None if aj is None else 100.0 * float(aj), "epe": track.get("epe"),
            "flipping": tmp.get("flip_once_pct"), "flipped": 100.0 * flipped_doc["flipped_mean"]}


def evaluate(run: Path, wrapper=None, tsdf_from: Path | None = None, name: str | None = None, mesh: str | None = None,
             data_dir=None, redo: bool = False) -> dict:
    from dynamic_shells.eval.protocol import open_run
    from dynamic_shells.post.metrics import mesh_eval
    from dynamic_shells.post.temporal import foreground_faces

    tic = time.perf_counter()
    kw = {"data_dir": data_dir} if data_dir else {}
    view = open_run(run, wrapper, **kw)
    doc = {"format": FORMAT, "run": str(run), "dataset": view.dataset, "scene": str(view.scene)}
    if mesh is not None:  # Flipped alone, on a stored mesh's foreground faces
        b = view.mesh(mesh)
        F = b.faces.long().to(view.device)
        fl = flipped_share(lambda t: b.verts_at(view.model, t, view.device), F, view.num_frames,
                           foreground_faces(b).to(view.device))
        ev = Path(run) / "eval" / f"mesh_{mesh}.json"
        ev = json.loads(ev.read_text()) if ev.is_file() else None
        doc.update(name=mesh, kind="stored mesh", flipped=fl, table=cells(ev, fl),
                   note=None if ev else f"no eval/mesh_{mesh}.json: run scripts.evaluate --mesh {mesh} for Flipping")
    else:
        check_som(view)
        name = name or ("carried_swapped" if tsdf_from else "carried")
        if tsdf_from:
            src_view = open_run(tsdf_from, wrapper)
            if str(src_view.scene) != str(view.scene):
                raise ValueError(f"{tsdf_from} is scene {src_view.scene}, {run} is {view.scene}")
            v, faces, info = tsdf_of(tsdf_from, src_view, redo)
            del src_view
        else:
            v, faces, info = tsdf_of(run, view, redo)
        binding, stats = carry(view, v, faces, source=f"frame-0 TSDF of {tsdf_from or run}")
        path = Path(run) / "meshes" / f"{name}.npz"
        binding.save(str(path))
        F = torch.as_tensor(faces, device=view.device).long()
        fl = flipped_share(lambda t: binding.frame_verts[t].to(view.device), F, view.num_frames)
        ev = mesh_eval(view, name)
        doc.update(name=name, kind="carried TSDF", tsdf_from=str(tsdf_from or run), tsdf=info, carry=stats,
                   flipped=fl, table=cells(ev, fl), mesh=str(path))
    doc["seconds"] = round(time.perf_counter() - tic, 1)
    return doc


def table(docs: list[dict]) -> dict:
    """The table row: means over the runs (scenes) of each cell that every run has."""
    row = {}
    for k in ("aj", "epe", "flipping", "flipped"):
        vals = [d["table"].get(k) for d in docs]
        row[k] = float(np.mean(vals)) if vals and all(x is not None for x in vals) else None
    return {"scenes": [d["scene"] for d in docs], **row}


def parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="carried", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", type=Path, nargs="+", metavar="RUN")
    p.add_argument("--tsdf-from", type=Path, help="carry this run's frame-0 TSDF instead (same scene; one RUN)")
    p.add_argument("--name", help="the carried mesh's name (default carried, or carried_swapped)")
    p.add_argument("--mesh", help="measure Flipped alone on the stored mesh meshes/<MESH>.npz (e.g. live)")
    p.add_argument("--data-dir", type=Path, help="the scene's data (default cfg.yaml's)")
    p.add_argument("--redo", action="store_true", help="recompute existing results (and the TSDF)")
    p.add_argument("--table", type=Path, help="also write the table row over the runs (their means) to this json")
    a = p.parse_args(argv)
    if a.tsdf_from and len(a.runs) != 1:
        p.error("--tsdf-from takes one RUN")
    if a.mesh and (a.tsdf_from or a.name):
        p.error("--mesh measures a stored mesh: no --tsdf-from / --name")
    return a


def main(argv=None, wrapper=None) -> list[dict]:
    a = parse(argv)
    from dynamic_shells.post.view import write_json

    tag = a.mesh or a.name or ("carried_swapped" if a.tsdf_from else "carried")
    docs = []
    for run in a.runs:
        out = run / "eval" / f"paper_carried_{tag}.json"
        if out.is_file() and not a.redo:
            doc = json.loads(out.read_text())
        else:
            doc = evaluate(run, wrapper, a.tsdf_from, a.name, a.mesh, a.data_dir, a.redo)
            write_json(out, doc)
        c = doc["table"]
        print(f"[carried] {doc['scene']} {tag}: AJ {c['aj']}, EPE {c['epe']}, flipping {c['flipping']}, flipped "
              f"{c['flipped']:.2f} % ({doc['seconds']} s) -> {out}")
        docs.append(doc)
    if a.table:
        row = table(docs)
        write_json(a.table, {"format": FORMAT + "-table", "name": tag, "runs": [str(r) for r in a.runs], **row})
        print(f"[carried] table over {len(docs)} scenes: {row}")
    return docs


if __name__ == "__main__":
    raise SystemExit("run it through the entry point: python -m scripts.evaluate carried RUN ...")
