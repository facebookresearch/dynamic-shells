# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""One flat colour per triangle fitted to the ground-truth images, and the textured-mesh
metrics, used by `scripts/texture.py`.

Stage 1 is the per-face mean of the GT pixels each face sits at; stage 2 is
Adam on `(1-l)*L1 + l*(1-SSIM)`, which is not separable. Geometry is frozen. The only
randomness is the refine view order, from a CPU generator seeded here and never the global
one, so the fit is bit-reproducible from any caller.
"""
from __future__ import annotations

import os
import os.path as osp
import time
from dataclasses import dataclass
from typing import Callable, NamedTuple

import numpy as np
import torch
from torch import Tensor

from dynamic_shells.milo import raster

#: `<work_dir>/textures/<name>/faces_rgb.npy`. External mesh readers spell both constants
#: themselves, so they must not change.
TEXTURE_DIR, TEXTURE_FILE = "textures", "faces_rgb.npy"
DEFAULT_ITERS, DEFAULT_LR, DEFAULT_LAMBDA_DSSIM, DEFAULT_SEED = 3000, 0.01, 0.2, 0
#: Stage 1 also rasterizes at `SUPERSAMPLE`x; a vertex within `DEPTH_TOL * z` of the depth buffer
#: is on the visible surface; a face no view measured takes its edge neighbours' mean colour if at
#: least `FILL_NBRS` of them were measured.
SUPERSAMPLE, DEPTH_TOL, FILL_NBRS = 3, 1e-3, 2
Progress = Callable[[str, int, int], None]


def texture_path(work_dir: str, name: str) -> str:
    return osp.join(work_dir, TEXTURE_DIR, name, TEXTURE_FILE)


def save_face_colors(path: str, colors: Tensor | np.ndarray) -> str:
    """Write `(F, 3)` float32 in [0, 1] to `path`, making its directory; returns `path`."""
    if isinstance(colors, Tensor):
        colors = colors.detach().clamp(0, 1).float().cpu().numpy()
    os.makedirs(osp.dirname(path) or ".", exist_ok=True)
    np.save(path, np.ascontiguousarray(np.clip(colors, 0.0, 1.0), np.float32))
    return path


class TextureView(NamedTuple):
    """One frame; unpacks as the 6-tuple the fit and the scoring iterate."""

    t: int
    w2c: Tensor  # (4, 4)
    K: Tensor  # (3, 3)
    img: Tensor  # (H, W, 3) in [0, 1]
    valid: Tensor  # (H, W) valid mask times the covisible mask
    fg: Tensor  # (H, W)


def views_of(dataset, device) -> list[TextureView]:
    """Every frame of a split. `valid` folds in the covisible mask, as the validator does
    (SoM's `flow3d/validator.py:114`): a region no train camera saw scores the dataset, not
    the run."""
    w2cs, Ks = dataset.get_w2cs(), dataset.get_Ks()
    covis = getattr(dataset, "covisible_masks", None)
    views = []
    for i in range(len(dataset.frame_names)):
        valid = dataset.valid_masks[i].to(device)
        if covis is not None:
            valid = valid * covis[i].to(device).float()
        views.append(TextureView(int(dataset.time_ids[i]), w2cs[i].to(device), Ks[i].to(device),
                                 dataset.imgs[i].to(device), valid, dataset.masks[i].to(device)))
    return views


class PosedMesh:
    """Frame index -> posed vertices, cached on the device: posing, not rasterizing,
    dominates a fit otherwise. `near` is the
    scene's mesh cull plane (`raster.render`), which every render of the fit uses."""

    def __init__(self, model, binding, device):
        self.model, self.binding, self.device = model, binding, device
        self.near = getattr(model, "mesh_near", raster.NEAR_EPS)
        self._cache: dict[int, Tensor] = {}

    @torch.no_grad()
    def __call__(self, t: int) -> Tensor:
        if t not in self._cache:
            self._cache[t] = self.binding.verts_at(self.model, t, self.device)
        return self._cache[t]


def initial_face_colors(binding, faces: Tensor, device) -> Tensor:
    """The binding's vertex colour averaged per face (mid-grey without one): what a face no
    camera sees keeps."""
    if getattr(binding, "vert_colors", None) is None:
        return torch.full((faces.shape[0], 3), 0.5, device=device)
    return (binding.vert_colors.to(device).float() / 255.0)[faces].mean(dim=1)


@torch.no_grad()
def closed_form(posed, faces: Tensor, views: list[TextureView], init: Tensor,
                img_wh: tuple[int, int], progress: Progress | None = None) -> tuple[Tensor, float]:
    """Per-face mean of the valid GT pixels it sits at over all views, `init` where it sits at
    none. Winning the z-buffer sample is not the test: a mesh finer than the image puts several
    faces in a pixel and the sample keeps one. A face sits at the pixels it wins at 1x or
    `SUPERSAMPLE`x and at those its vertices land on at the depth buffer. Returns `(colors,
    fraction of faces measured or filled)`."""
    progress = progress or (lambda *_: None)
    nf, (W, H), near = faces.shape[0], img_wh, getattr(posed, "near", raster.NEAR_EPS)
    acc = torch.zeros(nf, 3, device=faces.device, dtype=torch.float64)
    cnt = torch.zeros(nf, device=faces.device, dtype=torch.float64)
    ids = torch.arange(nf, device=faces.device)[:, None]

    def add(fid, rgb):
        acc.index_add_(0, fid, rgb.double())
        cnt.index_add_(0, fid, torch.ones_like(fid, dtype=torch.float64))

    for i, (t, w2c, K, img, valid, _) in enumerate(views):
        progress("closed_form", i, len(views))
        verts = posed(t)
        for s in (1, SUPERSAMPLE):  # the faces that win a valid sample, at both scales
            Ks = K.clone()
            Ks[:2] *= s  # fx, fy, cx, cy
            im, ok = (x.repeat_interleave(s, 0).repeat_interleave(s, 1) for x in (img, valid > 0.5))
            out = raster.render(verts, faces, w2c, Ks, (W * s, H * s), antialias=False,
                                need_normal=False, face_attrs=ids, near=near)
            cov = out["coverage"] & ok
            if bool(cov.any()):
                add(out["face_attrs"][..., 0][cov], im[cov])
        # Then, against that last (SUPERSAMPLE) render, the faces with a vertex at its depth. A
        # vertex lands in pixel floor(u), as `raster.to_clip` places it.
        v_cam = verts @ w2c[:3, :3].T + w2c[:3, 3]
        z = v_cam[:, 2]
        u, v = (Ks[j, j] * v_cam[:, j] / z + Ks[j, 2] for j in range(2))
        iu, iv = u.floor().long().clamp(0, W * s - 1), v.floor().long().clamp(0, H * s - 1)
        on = ((z > near) & (u >= 0) & (u < W * s) & (v >= 0) & (v < H * s)
              & cov[iv, iu] & ((z - out["depth"][iv, iu, 0]) / z <= DEPTH_TOL))[faces]
        add(ids.expand(-1, 3)[on], im[iv, iu][faces[on]])
    progress("closed_form", len(views), len(views))
    seen = cnt > 0
    colors = init.clone()
    colors[seen] = (acc[seen] / cnt[seen, None]).float()
    # One pass of hole filling: the surface is connected, so a hole inside a measured patch is
    # visible. Two neighbours, not one, because a back sheet meets the front rim along one edge.
    e = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]).sort(dim=1).values
    edges, edge = torch.unique(e, dim=0, return_inverse=True)
    face = ids[:, 0].repeat(3)
    m = torch.cat([colors.double(), torch.ones_like(cnt)[:, None]], 1) * seen[:, None]  # rgb, 1
    per_edge = m.new_zeros(len(edges), 4).index_add_(0, edge, m[face])
    nbr = torch.zeros_like(m).index_add_(0, face, per_edge[edge])  # sums over the edge neighbours
    holes = ~seen & (nbr[:, 3] >= FILL_NBRS)
    colors[holes] = (nbr[holes, :3] / nbr[holes, 3:]).float()
    return colors, float((seen | holes).float().mean())


def refine(posed, faces: Tensor, views: list[TextureView], colors: Tensor,
           img_wh: tuple[int, int], *, iters: int = DEFAULT_ITERS, lr: float = DEFAULT_LR,
           lambda_dssim: float = DEFAULT_LAMBDA_DSSIM, seed: int = DEFAULT_SEED,
           progress: Progress | None = None) -> tuple[Tensor, float]:
    """Adam from `colors`, one view per step in shuffled epochs. Returns `(colors, EMA of the
    loss at the last step)`, the only convergence signal."""
    from pytorch_msssim import SSIM

    progress = progress or (lambda *_: None)
    ssim = SSIM(data_range=1.0, size_average=True, channel=3).to(faces.device)
    param = torch.nn.Parameter(colors.clone())
    opt = torch.optim.Adam([param], lr=lr, eps=1e-15)
    g = torch.Generator().manual_seed(seed)
    order: list[int] = []
    ema = 0.0
    for it in range(iters):
        if it % 25 == 0:
            progress("refine", it, iters)
        if not order:
            order = torch.randperm(len(views), generator=g).tolist()
        t, w2c, K, img, valid, _ = views[order.pop()]
        pred = raster.render(posed(t), faces, w2c, K, img_wh, antialias=False, need_normal=False,
                             face_attrs=param, near=getattr(posed, "near", raster.NEAR_EPS))["face_attrs"]
        m = (valid > 0.5)[..., None]
        # SSIM over the whole frame: a windowed statistic of a punched-out image means nothing.
        l1 = ((pred - img).abs() * m).sum() / m.sum().clamp_min(1) / 3
        s = ssim(pred.permute(2, 0, 1)[None], img.permute(2, 0, 1)[None])
        loss = (1 - lambda_dssim) * l1 + lambda_dssim * (1 - s)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        value = float(loss.detach())
        ema = 0.4 * value + 0.6 * ema if it else value
    progress("refine", iters, iters)
    return param.detach().clamp(0, 1), ema


@dataclass(frozen=True)
class TextureFit:
    colors: Tensor  # (F, 3) float32 in [0, 1], on the mesh device
    faces_seen: float  # fraction stage 1 measured or filled; the rest kept the initial colour
    iters: int  # Adam steps taken, 0 when the refinement was skipped
    loss: float  # refine loss EMA at the last step, NaN when skipped
    seconds: dict[str, float]  # per stage, plus "total"
    posed: PosedMesh | None = None  # its warm vertex cache, so scoring does not re-pose


def fit_face_colors(model, binding, views: list[TextureView], img_wh: tuple[int, int], *,
                    posed: PosedMesh | None = None, iters: int = DEFAULT_ITERS,
                    lr: float = DEFAULT_LR, lambda_dssim: float = DEFAULT_LAMBDA_DSSIM,
                    seed: int = DEFAULT_SEED, skip_refine: bool = False, device=None,
                    progress: Progress | None = None) -> TextureFit:
    """Closed form, then Adam unless `skip_refine`. `views` must be the TRAIN split. Raises
    through `raster.require_available`: there is no fit without a correct nvdiffrast."""
    device = device or binding.faces.device
    raster.require_available()
    faces = binding.faces.to(device)
    posed = posed or PosedMesh(model, binding, device)
    init = initial_face_colors(binding, faces, device)
    seconds: dict[str, float] = {}
    t0 = time.perf_counter()
    colors, seen = closed_form(posed, faces, views, init, img_wh, progress=progress)
    seconds["closed_form"] = time.perf_counter() - t0
    loss = float("nan")
    if not skip_refine:
        t0 = time.perf_counter()
        colors, loss = refine(posed, faces, views, colors, img_wh, iters=iters, lr=lr,
                              lambda_dssim=lambda_dssim, seed=seed, progress=progress)
        seconds["refine"] = time.perf_counter() - t0
    seconds["total"] = sum(seconds.values())
    return TextureFit(colors.clamp(0, 1), seen, 0 if skip_refine else iters, loss, seconds, posed)


@torch.no_grad()
def score(posed, faces: Tensor | None, views: list[TextureView], colors: Tensor | None,
          img_wh: tuple[int, int], *, metrics) -> dict:
    """Textured-mesh PSNR/SSIM/LPIPS, whole/fg/bg, with the validator's masks and its metric
    classes `metrics` = (PSNR, SSIM, LPIPS): built with no
    argument, an instance takes `.to(device)`, `.update(pred, gt, mask)`, `len()` (updates so far)
    and `.compute()`, as SoM's `flow3d.metrics`. Uncovered pixels score black: a hole is a rendering
    failure. No mesh (`faces` None) or an empty one gives NaN and a `note`."""
    if faces is None or faces.shape[0] == 0:
        nan = float("nan")
        return {"coverage": nan, "note": "no mesh" if faces is None else "empty mesh (0 faces)",
                **{k: dict.fromkeys(("psnr", "ssim", "lpips"), nan) for k in ("whole", "fg", "bg")}}
    psnr, ssim, lpips = metrics
    ms = {k: (psnr(), ssim(), lpips().to(faces.device)) for k in ("whole", "fg", "bg")}
    cov_frac = []
    for t, w2c, K, img, valid, fg in views:
        out = raster.render(posed(t), faces, w2c, K, img_wh, antialias=False, need_normal=False,
                            face_attrs=colors, near=getattr(posed, "near", raster.NEAR_EPS))
        pred, gt, v = out["face_attrs"][None], img[None], (valid > 0.5).float()[None]
        if float(v.sum()) > 0:
            cov_frac.append(float((out["coverage"].float() * v[0]).sum() / v.sum()))
        for k, mask in (("whole", v), ("fg", v * fg[None]), ("bg", v * (1 - fg[None]))):
            if float(mask.sum()) > 0:
                for m in ms[k]:
                    m.update(pred, gt, mask)
    out = {"coverage": float(np.mean(cov_frac)) if cov_frac else float("nan")}
    for k, (p, s, lp) in ms.items():
        if len(p):
            out[k] = {"psnr": float(p.compute()), "ssim": float(s.compute()),
                      "lpips": float(lp.compute())}
    return out
