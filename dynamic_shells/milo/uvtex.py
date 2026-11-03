# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The UV texture of a mesh sequence with one connectivity (the method's post-processing texture, after `qslim`).

One atlas and one texture for the whole sequence: the faces carry it to every frame, so a texel is the same surface
point in every frame. The mesh is never changed: UVs are per corner (`faces_uv` indexes `uv`), seams split corners.

- `unwrap`: xatlas charts and packs the faces at a few poses of the sequence (7 evenly spaced frames); the atlas
  with the lowest texture stretch over EVERY frame is kept (Sander et al. 2001's L2 stretch of each triangle's
  UV -> 3D map, areas normalised per frame, area-weighted RMS; the mean over frames).
- `bake`: per-face colours rasterised into the atlas, gutters filled by dilation: the fit's initialisation, and
  what a texel no view sees keeps.
- `fit`: the texture fitted to the training views (every view, every frame) through bilinear lookups, on the pixels
  the mesh covers AND the dataset's foreground mask says foreground (both eroded 1 px, so no background colour leaks
  in): L1 + 0.2 (1 - SSIM) with the ground truth outside the mask, Adam 0.01 -> 0.001 (cosine), 8 epochs and at
  least 4,056 steps. Bilinear, not mipmapped: a mipmap level spreads tiny gradients over texels no view supervises,
  and Adam's normalised steps make them drift, while the same steps through bilinear lookups never drift.
- `render`: faces carrying the atlas sample it; the others keep their per-face colours.

xatlas: pip `xatlas` (MIT).
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger as guru
from torch import Tensor

from dynamic_shells.milo import raster

#: The texture's size (texels a side) and the atlas packing resolution (xatlas packs at 2048 with 4-texel padding).
#: 256: finer textures speckle where few views see them, since texels between the fit's pixel samples are then
#: unconstrained.
SIZE, PACK = 256, 2048
EPOCHS, BATCH, LR, LR_END, LAMBDA_DSSIM, SEED = 8, 8, 0.01, 0.001, 0.2, 0
#: The fewest optimizer steps a fit takes (8 epochs of 507 batches of 8 over a 4,050-view Panoptic sequence); a
#: monocular scene has one view a frame, so its epochs repeat until it gets as many.
MIN_STEPS = 4056
#: nvdiffrast's texture filter for the fit and every render of the texture.
FILTER = "linear"


def stretch_per_frame(faces, frame_verts, uv, faces_uv, eps=1e-14):
    """(T,) area-weighted RMS L2 stretch and (T,) area-weighted mean conformal distortion of the atlas at each frame."""
    d = uv[faces_uv].astype(np.float64)
    d1, d2 = d[:, 1] - d[:, 0], d[:, 2] - d[:, 0]
    a_uv = 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    ok_uv = np.abs(a_uv) > eps
    inv = np.zeros((len(faces), 2, 2))
    inv[ok_uv] = np.linalg.inv(np.stack([d1, d2], -1)[ok_uv])
    l2, conf = [], []
    for v in frame_verts:
        v = v.astype(np.float64)
        e1, e2 = v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]]
        a3 = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
        ok = ok_uv & (a3 > eps)
        J = np.stack([e1, e2], -1) @ inv
        s = np.linalg.svd(J[ok], compute_uv=False) * np.sqrt(np.abs(a_uv[ok]).sum() / a3[ok].sum())
        w = a3[ok] / a3[ok].sum()
        l2.append(float(np.sqrt((w * (s[:, 0] ** 2 + s[:, 1] ** 2) / 2).sum())))
        conf.append(float((w * s[:, 0] / np.maximum(s[:, 1], 1e-12)).sum()))
    return np.array(l2), np.array(conf)


def _unwrap(args):
    import xatlas

    faces, verts, size, t = args
    tic = time.time()
    at = xatlas.Atlas()
    at.add_mesh(verts.astype(np.float32), faces.astype(np.uint32))
    po = xatlas.PackOptions()
    po.resolution, po.padding, po.bilinear = size, 4, True
    at.generate(xatlas.ChartOptions(), po)
    vmap, ind, uv = at[0]
    ind = ind.reshape(-1, 3).astype(np.int32)
    if not np.array_equal(vmap[ind], faces):
        raise AssertionError("xatlas changed the faces")
    return t, uv.astype(np.float32), ind, int(at.chart_count), float(np.mean(at.utilization)), time.time() - tic


def unwrap(faces, frame_verts, size: int = PACK, candidates=None, workers: int = 8):
    """-> (uv (U, 2) float32, faces_uv (F, 3) int32, info). `frame_verts` (T, V, 3) numpy; `faces` (F, 3) into it."""
    faces = np.asarray(faces, dtype=np.int64)
    T = frame_verts.shape[0]
    if candidates is None:
        candidates = sorted(set(np.linspace(0, T - 1, 7).round().astype(int).tolist()))
    jobs = [(faces, frame_verts[t], size, t) for t in candidates]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(min(workers, len(jobs))) as ex:
            results = list(ex.map(_unwrap, jobs))
    else:
        results = [_unwrap(j) for j in jobs]
    table, best = [], None
    for t, uv, ind, charts, util, sec in results:
        l2, conf = stretch_per_frame(faces, frame_verts, uv, ind)
        row = {"pose": t, "charts": charts, "utilization": round(util, 4), "seconds": round(sec, 1),
               "l2_stretch_mean": round(float(l2.mean()), 5), "l2_stretch_max_frame": round(float(l2.max()), 5),
               "conformal_mean": round(float(conf.mean()), 5), "conformal_max_frame": round(float(conf.max()), 5)}
        table.append(row)
        if best is None or float(l2.mean()) < best[0]:
            best = (float(l2.mean()), t, uv, ind, row)
    _, t, uv, ind, row = best
    return uv, ind, {"pack": size, "chosen_pose": t, "chosen": row, "candidates": table,
                     "uv_convention": "OpenGL/OBJ: v = 0 at the bottom of the texture image"}


def _window(device, size=11, sigma=1.5):
    g = torch.exp(-((torch.arange(size, device=device) - size // 2) ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :])[None, None].expand(3, 1, size, size).contiguous()


def _ssim(a, b, w):
    """SSIM of two (H, W, 3) images, D3DGS's formula (Gaussian 11, sigma 1.5, zero padding)."""
    x, y = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    c = lambda t: F.conv2d(t, w, padding=5, groups=3)  # noqa: E731
    mx, my = c(x), c(y)
    sxx, syy, sxy = c(x * x) - mx ** 2, c(y * y) - my ** 2, c(x * y) - mx * my
    return (((2 * mx * my + 1e-4) * (2 * sxy + 9e-4)) / ((mx ** 2 + my ** 2 + 1e-4) * (sxx + syy + 9e-4))).mean()


def _erode(m, px=1):
    return -F.max_pool2d(-m[None, None].float(), 2 * px + 1, stride=1, padding=px)[0, 0] > 0.5


@torch.no_grad()
def bake(uv: Tensor, faces_uv: Tensor, face_rgb: Tensor, size: int = SIZE) -> tuple[Tensor, float]:
    """Per-face colours rasterised into the atlas (row r <-> v = (r + 0.5) / size), gaps filled by dilation;
    -> (texture (size, size, 3), the share of texels inside charts)."""
    dr, dev = raster.nvdr(), uv.device
    clip = torch.cat([uv * 2 - 1, torch.zeros_like(uv[:, :1]), torch.ones_like(uv[:, :1])], 1)[None].contiguous()
    rast, _ = dr.rasterize(raster.context(dev), clip, faces_uv.int().contiguous(), (size, size))
    fid = rast[0, ..., 3].long()
    tex = torch.zeros(size, size, 3, device=dev)
    m = fid > 0
    tex[m] = face_rgb[fid[m] - 1]
    filled = m.float()
    for _ in range(64):  # push colours into the gutters (mipmaps read them)
        if bool(filled.all()):
            break
        num = F.avg_pool2d((tex * filled[..., None]).permute(2, 0, 1)[None], 3, 1, 1)[0].permute(1, 2, 0)
        den = F.avg_pool2d(filled[None, None], 3, 1, 1)[0, 0]
        new = (den > 0) & (filled == 0)
        tex[new] = num[new] / den[new][:, None]
        filled = torch.maximum(filled, new.float())
    tex[filled == 0] = face_rgb.mean(0)
    return tex, float(m.float().mean())


def _lookup(clip, faces, uv, faces_uv, tex, keep, hw, filter_mode: str = FILTER):
    """The texture at each covered pixel of the faces `keep`: (H, W, 3), coverage (H, W), the raster."""
    dr = raster.nvdr()
    rast, rdb = dr.rasterize(raster.context(clip.device), clip.contiguous(), faces[keep].int().contiguous(), hw,
                             grad_db=True)
    uvi, uvda = dr.interpolate(uv[None].contiguous(), rast, faces_uv[keep].int().contiguous(), rast_db=rdb,
                               diff_attrs="all")
    col = dr.texture(tex[None].contiguous(), uvi, uvda, filter_mode=filter_mode, boundary_mode="clamp")[0]
    return col, rast[0, ..., 3] > 0, rast


def fit(posed, faces: Tensor, uv: Tensor, faces_uv: Tensor, views, init: Tensor, *, epochs: int = EPOCHS,
        batch: int = BATCH, lr: float = LR, lr_end: float = LR_END, lambda_dssim: float = LAMBDA_DSSIM,
        near: float = raster.NEAR_EPS, seed: int = SEED, min_steps: int = MIN_STEPS,
        filter_mode: str = FILTER) -> tuple[Tensor, dict]:
    """The texture (size, size, 3) in [0, 1] fitted to `views`, from `init`. `posed(t)`: (V, 3) the mesh's vertices
    at frame t on the device; `faces` (F, 3), `faces_uv` (F, 3) into `uv` (U, 2); `views`: (t, w2c, K, image uint8
    (H, W, 3), mask bool (H, W)) with the mask = dataset foreground x valid pixels. `epochs` passes over the views,
    or more, until `MIN_STEPS` steps."""
    torch.manual_seed(seed)
    dev = faces.device
    tex = torch.nn.Parameter(init.clone().contiguous())
    opt = torch.optim.Adam([tex], lr=lr)
    win = _window(dev)
    n = len(views)
    epochs = max(epochs, math.ceil(min_steps / math.ceil(n / batch)))
    steps = epochs * math.ceil(n / batch)
    step, hist, tic = 0, [], time.time()
    for ep in range(epochs):
        order = torch.randperm(n).tolist()
        e_l1, e_px = 0.0, 0
        for b0 in range(0, n, batch):
            for g in opt.param_groups:
                g["lr"] = lr_end + 0.5 * (lr - lr_end) * (1 + math.cos(math.pi * step / max(steps - 1, 1)))
            opt.zero_grad(set_to_none=True)
            for i in order[b0:b0 + batch]:
                t, w2c, K, img, mask = views[i]
                H, W = img.shape[:2]
                clip, z = raster.to_clip(posed(t), w2c, K, (W, H), near)
                keep = raster.visible_faces(z, faces, near) & raster.in_view(clip, faces)
                if not bool(keep.any()):
                    continue
                col, cov, _ = _lookup(clip, faces, uv, faces_uv, tex, keep, (H, W), filter_mode)
                m = _erode(cov) & _erode(mask.to(dev))
                if not bool(m.any()):
                    continue
                gt = img.to(dev).float() / 255
                l1 = (col - gt).abs()[m].mean()
                loss = l1 + lambda_dssim * (1 - _ssim(torch.where(m[..., None], col, gt), gt, win))
                (loss / batch).backward()
                e_l1 += float(l1) * int(m.sum())
                e_px += int(m.sum())
            opt.step()
            with torch.no_grad():
                tex.clamp_(0, 1)
            step += 1
        hist.append({"epoch": ep, "l1": e_l1 / max(e_px, 1), "mask_pixels": e_px, "seconds": round(time.time() - tic, 1)})
        if ep % max(epochs // 8, 1) == 0 or ep == epochs - 1:
            guru.info(f"uv texture epoch {ep}/{epochs}: masked L1 {hist[-1]['l1']:.5f} ({hist[-1]['seconds']} s)")
    stats = {"size": int(init.shape[0]), "epochs": epochs, "batch": batch, "lr": lr, "lr_end": lr_end,
             "lambda_dssim": lambda_dssim, "views": n, "steps": steps, "near": near, "seed": seed, "history": hist,
             "min_steps": min_steps, "filter": filter_mode,
             "seconds": round(time.time() - tic, 1)}
    return tex.detach().clamp(0, 1), stats


@dataclass
class UVTexture:
    """A mesh's atlas: `uv` (U, 2), `faces_uv` (Fu, 3) into it, `uv_faces` (Fu,) the mesh faces carrying it, and the
    texture (S, S, 3) in [0, 1], row r <-> v = (r + 0.5) / S (the PNG is stored flipped: OBJ convention)."""

    uv: Tensor
    faces_uv: Tensor
    uv_faces: Tensor
    texture: Tensor
    meta: dict | None = None

    def save(self, out_dir: Path, also: dict | None = None) -> None:
        """uv.npz, texture.png and texture_<S>.png (S its size); `also`: {size: texture} more textures fitted on the
        same atlas, each written as texture_<size>.png."""
        import imageio.v2 as imageio

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = out_dir / ".uv.tmp.npz"
        with open(tmp, "wb") as f:
            np.savez(f, uv=self.uv.cpu().numpy().astype(np.float32),
                     faces_uv=self.faces_uv.cpu().numpy().astype(np.int32),
                     uv_faces=self.uv_faces.cpu().numpy().astype(np.int32),
                     meta=np.array(json.dumps(self.meta or {}, default=lambda x: x.tolist())))
        tmp.replace(out_dir / "uv.npz")
        for name, tex in [("texture", self.texture), (f"texture_{self.texture.shape[0]}", self.texture),
                          *((f"texture_{s}", t) for s, t in (also or {}).items())]:
            img = (tex.cpu().numpy()[::-1] * 255 + 0.5).clip(0, 255).astype(np.uint8)
            imageio.imwrite(out_dir / f".{name}.tmp.png", img)
            (out_dir / f".{name}.tmp.png").replace(out_dir / f"{name}.png")

    @staticmethod
    def load(out_dir: Path, device="cpu") -> UVTexture | None:
        import imageio.v2 as imageio

        out_dir = Path(out_dir)
        if not (out_dir / "uv.npz").is_file() or not (out_dir / "texture.png").is_file():
            return None
        with np.load(out_dir / "uv.npz", allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        img = np.asarray(imageio.imread(out_dir / "texture.png"), dtype=np.float32)[..., :3][::-1] / 255.0
        t = lambda k, dt: torch.as_tensor(d[k], dtype=dt, device=device)  # noqa: E731
        return UVTexture(uv=t("uv", torch.float32), faces_uv=t("faces_uv", torch.long),
                         uv_faces=t("uv_faces", torch.long),
                         texture=torch.as_tensor(img.copy(), device=device),
                         meta=json.loads(str(d["meta"])) if "meta" in d else None)

    def all_faces(self, num_faces: int) -> tuple[Tensor, Tensor, Tensor]:
        """-> (uv with a dummy row 0, faces_uv for every mesh face (0 off the atlas), carries (F,) bool)."""
        dev = self.uv.device
        uv = torch.cat([torch.zeros(1, 2, device=dev), self.uv])
        fuv = torch.zeros(num_faces, 3, dtype=torch.long, device=dev)
        fuv[self.uv_faces] = self.faces_uv + 1
        carries = torch.zeros(num_faces, dtype=torch.bool, device=dev)
        carries[self.uv_faces] = True
        return uv, fuv, carries


@torch.no_grad()
def render(verts: Tensor, faces: Tensor, w2c: Tensor, K: Tensor, img_wh, colors: Tensor, uvt: UVTexture,
           near: float = raster.NEAR_EPS, prepared=None) -> tuple[Tensor, Tensor]:
    """(H, W, 3) image, (H, W) coverage: faces carrying the atlas sample the texture, the others their per-face colour.
    `prepared`: `uvt.all_faces(F)` on the device (computed once per mesh)."""
    W, H = int(img_wh[0]), int(img_wh[1])
    uv, fuv, carries = prepared if prepared is not None else uvt.all_faces(faces.shape[0])
    clip, z = raster.to_clip(verts, w2c, K, (W, H), near)
    keep = raster.visible_faces(z, faces, near) & raster.in_view(clip, faces)
    if not bool(keep.any()):
        return torch.zeros(H, W, 3, device=verts.device), torch.zeros(H, W, dtype=torch.bool, device=verts.device)
    idx = torch.nonzero(keep).flatten()
    flt = (uvt.meta or {}).get("filter", FILTER)
    tcol, cov, rast = _lookup(clip, faces, uv, fuv, uvt.texture.to(verts.device), keep, (H, W), flt)
    fid = rast[0, ..., 3].long() - 1
    orig = torch.full_like(fid, -1)
    orig[cov] = idx[fid[cov]]
    img = torch.zeros(H, W, 3, device=verts.device)
    img[cov] = colors[orig[cov]]
    tex_px = cov & carries[orig.clamp_min(0)]
    img[tex_px] = tcol[tex_px]
    return img, cov


def write_obj(path: Path, verts, faces, uv, faces_uv, png_name: str) -> None:
    """OBJ + MTL with the texture (OBJ convention: v up, image row 0 = v 1)."""
    path = Path(path)
    mtl = path.with_suffix(".mtl")
    mtl.write_text(f"newmtl shell\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nillum 1\nmap_Kd {png_name}\n")
    with open(path, "w") as h:
        h.write(f"mtllib {mtl.name}\nusemtl shell\n")
        np.savetxt(h, np.asarray(verts), fmt="v %.6f %.6f %.6f")
        np.savetxt(h, np.asarray(uv), fmt="vt %.6f %.6f")
        f = np.concatenate([np.asarray(faces) + 1, np.asarray(faces_uv) + 1], 1)[:, [0, 3, 1, 4, 2, 5]]
        np.savetxt(h, f, fmt="f %d/%d %d/%d %d/%d")
