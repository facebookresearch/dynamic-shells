# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The textured mesh on the protocol's held-out views: the main table's and the Texture table's mesh PSNR, SSIM and
LPIPS.

Textures, one colour per face, fitted to the training views by the release's own fit (`milo/texture.py`: the closed
form, then Adam), in DATASET WORLD:
- `frame`: each frame's own colours, fitted to that frame's training views (50 Adam steps per view, at most 1,000);
- `fixed`: one colour per face for the whole sequence (one connectivity), fitted jointly to every frame's training
  views (Panoptic: every 5th frame), 3,000 Adam steps.
Both are stored as 8-bit colours, as scored. A face is `seen` when it wins a valid pixel sample of a training view at
1x or 3x, or one of its vertices lands on that view's 3x depth buffer (the closed form's own test): per frame for
`frame`, over the fit's views for `fixed`.

Scoring, per scored view (`protocol.scored`) and frame: the mesh rendered with each texture, holes black.
`unmasked` = the protocol's valid mask, `masked` = valid x fg; `unmasked_seen` / `masked_seen` exclude the pixels of
unseen faces (what the tables print on Kubric, iPhone and NVIDIA). The metric classes are Shape of Motion's masked
mPSNR / mSSIM / mLPIPS (Alex), every cell, except Panoptic's unmasked one: Dynamic 3D Gaussians' calc_psnr /
calc_ssim and LPIPS-VGG on the full frame, its protocol. Both come from the upstreams, through
the run's view and the upstream registry. Panoptic's scored renders cull faces with a vertex nearer than 0.15 x the
scene radius (recorded as protocol `paper_v1-near`; it clears the held-out cameras' dome housings); the fits keep the
0.2 m kernel cull.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch

from dynamic_shells.eval import protocol
from dynamic_shells.milo import raster
from dynamic_shells.milo.texture import SUPERSAMPLE, TextureView, closed_form, refine

FRAME_ITERS_PER_VIEW, FRAME_ITERS_MAX = 50, 1000
FIXED_ITERS = 3000
#: The fixed texture's frame stride: Panoptic's 27 training views a frame, every 5th frame.
FIXED_STRIDE = {"panoptic": 5}
#: The mesh cull plane of the fits and of the unculled renders: D3DGS's 0.2 m on Panoptic, where both of its kernels
#: cull (`d3dgs_wrapper/scene.py`), the rasterizer's own elsewhere.
FIT_NEAR = {"panoptic": 0.2}
#: Panoptic's evaluation-only near cull, as a fraction of the scene radius (`eval_near`).
EVAL_NEAR_FRAC = {"panoptic": 0.15}
TEXTURES = ("frame", "fixed")
VARIANTS = ("unmasked", "masked", "unmasked_seen", "masked_seen")
#: The cells the tables print: (variant for the full frame, variant for the masked cell) per dataset.
TABLE_VARIANTS = {"panoptic": ("unmasked", "masked")}
TABLE_DEFAULT = ("unmasked_seen", "masked_seen")


def fit_near(dataset: str) -> float:
    return FIT_NEAR.get(protocol.protocol_dataset(dataset), raster.NEAR_EPS)


def eval_near(S) -> float | None:
    """Panoptic: 0.15 x the scene radius (1.1 x the largest distance of a frame-0 camera centre, train and held-out,
    from their mean: the 3DGS / D3DGS rule); None elsewhere (the fit's cull)."""
    frac = EVAL_NEAR_FRAC.get(S.dataset)
    if frac is None:
        return None
    cams = [c for c in list(S.train) + list(S.test) if c.t == 0]
    centres = np.stack([-c.w2c_np[:3, :3].T @ c.w2c_np[:3, 3] for c in cams])
    radius = 1.1 * float(np.linalg.norm(centres - centres.mean(0), axis=1).max())
    return frac * radius


# ------------------------------------------------------------------------------------------------ rendering
def rasterize(verts, faces, w2c, K, wh, near: float, face_attrs=None, need_normal=True) -> dict:
    """`raster.rasterize` plus each pixel's face (-1 off coverage) and barycentrics: depth, coverage, fid, bary, and
    the per-face `face_attrs` and view-space `normal` per pixel."""
    W, H = wh
    dev = verts.device
    if faces.shape[0] == 0:
        z = torch.zeros(H, W, device=dev)
        return {"depth": z, "coverage": z.bool(), "fid": torch.full((H, W), -1, dtype=torch.long, device=dev),
                "normal": torch.zeros(H, W, 3, device=dev), "bary": torch.zeros(H, W, 2, device=dev),
                "face_attrs": None if face_attrs is None else torch.zeros(H, W, face_attrs.shape[1], device=dev)}
    rast, clip, z_view, keep, tri = raster.rasterize(verts, faces, w2c, K, wh, near)
    if rast is None:
        return rasterize(verts, faces[:0], w2c, K, wh, near, face_attrs, need_normal)
    cov = rast[0, ..., 3] > 0
    kid = rast[0, ..., 3].long() - 1
    orig = torch.nonzero(keep)[:, 0]
    fid = torch.full((H, W), -1, dtype=torch.long, device=dev)
    fid[cov] = orig[kid[cov]]
    depth = raster.interpolate(z_view[None, :, None].contiguous(), rast, tri)[0, ..., 0] * cov
    out = {"depth": depth, "coverage": cov, "fid": fid, "bary": rast[0, ..., :2]}
    if face_attrs is not None:
        img = face_attrs.new_zeros(H, W, face_attrs.shape[1])
        img[cov] = face_attrs[fid[cov]]
        out["face_attrs"] = img
    if need_normal:
        v_cam = verts @ w2c[:3, :3].T + w2c[:3, 3]
        u, inv = torch.unique(fid[cov], return_inverse=True)
        n = raster.face_normals(v_cam, faces[u])
        normal = torch.zeros(H, W, 3, device=dev)
        normal[cov] = n[inv]
        out["normal"] = normal
    return out


class Posed:
    """`posed(t)` for the release's texture fit over a {t: verts} dict, with its cull plane."""

    def __init__(self, verts: dict, near: float):
        self.verts, self.near = verts, near

    def __call__(self, t):
        return self.verts[t]


def texture_views(S, cams, device) -> list[TextureView]:
    out = []
    for c in cams:
        img = torch.from_numpy(S.image(c).copy()).to(device).float() / 255
        valid = S.valid(c)
        valid = torch.ones(img.shape[:2], device=device) if valid is None else torch.from_numpy(valid).to(device).float()
        fg = S.fg(c)
        fg = torch.zeros(img.shape[:2], device=device) if fg is None else torch.from_numpy(fg).to(device).float()
        w2c, K = protocol.tensors(c, device)
        out.append(TextureView(c.t, w2c, K, img, valid, fg))
    return out


def train_by_t(S) -> dict:
    by = {}
    for c in S.train:
        by.setdefault(c.t, []).append(c)
    return by


def to_u8(colors: torch.Tensor) -> np.ndarray:
    return (colors.clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)


def from_u8(colors: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(colors.astype(np.float32) / 255).to(device)


# ------------------------------------------------------------------------------------------------ textures
def fit_frame(S, mesh, t, by_t, wh, near):
    """Frame t's own colours: (F, 3) uint8 and the fit's record."""
    faces, dev = mesh.faces, mesh.device
    if faces.shape[0] == 0:
        return np.zeros((0, 3), np.uint8), {"t": t, "faces": 0}
    views = texture_views(S, by_t[t], dev)
    posed = Posed({t: mesh.verts(t)}, near)
    init = torch.full((faces.shape[0], 3), 0.5, device=dev)
    colors, seen = closed_form(posed, faces, views, init, wh)
    iters = min(FRAME_ITERS_MAX, FRAME_ITERS_PER_VIEW * len(views))
    colors, loss = refine(posed, faces, views, colors, wh, iters=iters)
    return to_u8(colors), {"t": t, "faces": int(faces.shape[0]), "views": len(views), "seen": round(seen, 4),
                           "iters": iters, "loss": round(float(loss), 5)}


def fit_fixed(S, mesh, by_t, wh, near, stride):
    """One colour per face for the sequence: (F, 3) uint8 and the fit's record."""
    frames = list(range(0, S.T, stride))
    views = [v for t in frames for v in texture_views(S, by_t[t], mesh.device)]
    faces = mesh.faces
    posed = Posed({t: mesh.verts(t) for t in frames}, near)
    init = torch.full((faces.shape[0], 3), 0.5, device=mesh.device)
    colors, seen = closed_form(posed, faces, views, init, wh)
    colors, loss = refine(posed, faces, views, colors, wh, iters=FIXED_ITERS)
    return to_u8(colors), {"faces": int(faces.shape[0]), "frames": len(frames), "stride": stride,
                           "views": len(views), "faces_seen_or_filled": round(float(seen), 4), "iters": FIXED_ITERS,
                           "loss": round(float(loss), 5)}


def seen_mask(verts_of, faces, views, wh, near) -> torch.Tensor:
    """(F,) bool: the faces that win a valid pixel sample of some view at 1x or 3x, or have a vertex on its 3x depth
    buffer (`verts_of`: {t: verts})."""
    seen = torch.zeros(faces.shape[0], dtype=torch.bool, device=faces.device)
    for v in views:
        for s in (1, 3):
            Ks = v.K.clone()
            Ks[:2] *= s
            ok = (v.valid > 0.5).repeat_interleave(s, 0).repeat_interleave(s, 1)
            r = rasterize(verts_of[v.t], faces, v.w2c, Ks, (wh[0] * s, wh[1] * s), near, need_normal=False)
            cov = r["coverage"] & ok
            if bool(cov.any()):
                seen[r["fid"][cov]] = True
            if s == 3:  # faces finer than a sample: seen when a vertex lands on the depth buffer
                V = verts_of[v.t]
                vc = V @ v.w2c[:3, :3].T + v.w2c[:3, 3]
                z = vc[:, 2]
                W3, H3 = wh[0] * s, wh[1] * s
                u = Ks[0, 0] * vc[:, 0] / z.clamp_min(1e-9) + Ks[0, 2]
                q = Ks[1, 1] * vc[:, 1] / z.clamp_min(1e-9) + Ks[1, 2]
                iu, iv = u.floor().long().clamp(0, W3 - 1), q.floor().long().clamp(0, H3 - 1)
                on = ((z > near) & (u >= 0) & (u < W3) & (q >= 0) & (q < H3) & cov[iv, iu]
                      & ((z - r["depth"][iv, iu]) / z.clamp_min(1e-9) <= 1e-3))
                fv = on[faces].any(1)
                if bool(fv.any()):
                    seen[torch.nonzero(fv)[:, 0]] = True
    return seen


def textures(S, mesh, which, given: Path | None, out_dir: Path | None, log) -> dict:
    """{"frame": {t: (F, 3) uint8}, "fixed": (F, 3) uint8}: fitted, or read from `given` (fixed/faces_rgb.npy, or
    fixed_v2/ when present, and frame/tNNNN_faces_rgb.npy); a fit is saved to `out_dir` in that layout. The seen faces
    go with them (`seen_masks`)."""
    near, wh, by_t = fit_near(S.dataset), S.train[0].wh, train_by_t(S)
    out = {}
    if "frame" in which:
        tic, cols, recs = time.perf_counter(), {}, []
        for t in range(S.T):
            if given is not None:
                cols[t] = np.load(given / "frame" / f"t{t:04d}_faces_rgb.npy")
                continue
            cols[t], rec = fit_frame(S, mesh, t, by_t, wh, near)
            recs.append(rec)
            if out_dir is not None:
                _save(out_dir / "frame" / f"t{t:04d}_faces_rgb.npy", cols[t])
        out["frame"] = cols
        log["frame"] = {"source": str(given) if given else "fit", "seconds": round(time.perf_counter() - tic, 1),
                        "iters": recs[0]["iters"] if recs else None,
                        "loss_mean": _mean([r.get("loss") for r in recs]),
                        "per_frame": {k: [r.get(k) for r in recs] for k in ("seen", "loss")} if recs else None}
    if "fixed" in which:
        tic = time.perf_counter()
        if given is not None:
            p = next((given / d / "faces_rgb.npy" for d in ("fixed_v2", "fixed") if (given / d / "faces_rgb.npy").is_file()),
                     given / "fixed" / "faces_rgb.npy")
            out["fixed"], rec = np.load(p), {"source": str(p)}
        else:
            out["fixed"], rec = fit_fixed(S, mesh, by_t, wh, near, FIXED_STRIDE.get(S.dataset, 1))
            rec["source"] = "fit"
            if out_dir is not None:
                _save(out_dir / "fixed" / "faces_rgb.npy", out["fixed"])
        log["fixed"] = rec | {"seconds": round(time.perf_counter() - tic, 1)}
    for k, v in (("frame", out.get("frame", {}).values()), ("fixed", [out["fixed"]] if "fixed" in out else [])):
        bad = [c.shape for c in v if c.shape != (mesh.num_faces, 3)]
        if bad:
            raise ValueError(f"{k} texture: {bad[0][0]} faces, the mesh {mesh.num_faces}")
    return out


def seen_masks(S, mesh, which, given: Path | None = None, out_dir: Path | None = None, log=None) -> dict:
    """{"frame": {t: (F,) bool}, "fixed": (F,) bool}: the faces the texture's training views see; read from `given`
    with its textures when it has them (frame/tNNNN_seen.npz, fixed/seen.npz), else measured, and a measurement saved
    to `out_dir` in that layout."""
    near, wh, by_t, out = fit_near(S.dataset), S.train[0].wh, train_by_t(S), {}
    log = {} if log is None else log
    if "frame" in which:
        out["frame"], src = {}, set()
        for t in range(S.T):
            p = _seen_file(given, "frame", f"t{t:04d}_")
            if p is not None:
                out["frame"][t] = load_seen(p, mesh.device)
                src.add("given")
                continue
            views = texture_views(S, by_t[t], mesh.device)
            out["frame"][t] = seen_mask({t: mesh.verts(t)}, mesh.faces, views, wh, near)
            src.add("measured")
            if out_dir is not None:
                save_seen(out_dir / "frame" / f"t{t:04d}_seen.npz", out["frame"][t])
        log["seen_frame"] = "+".join(sorted(src))
    if "fixed" in which:
        p = _seen_file(given, "fixed", "")
        if p is not None:
            out["fixed"], log["seen_fixed"] = load_seen(p, mesh.device), "given"
        else:
            frames = list(range(0, S.T, FIXED_STRIDE.get(S.dataset, 1)))
            views = [v for t in frames for v in texture_views(S, by_t[t], mesh.device)]
            out["fixed"], log["seen_fixed"] = seen_mask({t: mesh.verts(t) for t in frames}, mesh.faces, views, wh, near), "measured"
            if out_dir is not None:
                save_seen(out_dir / "fixed" / "seen.npz", out["fixed"])
    for k, v in (("frame", out.get("frame", {}).values()), ("fixed", [out["fixed"]] if "fixed" in out else [])):
        if any(x.shape[0] != mesh.num_faces for x in v):
            raise ValueError(f"{k} seen faces: not the mesh's {mesh.num_faces} faces")
    return out


def _seen_file(given: Path | None, kind: str, prefix: str) -> Path | None:
    if given is None:
        return None
    dirs = ("fixed_v2", "fixed") if kind == "fixed" else ("frame",)
    return next((given / d / f"{prefix}{n}.npz" for d in dirs for n in ("seen2", "seen")
                 if (given / d / f"{prefix}{n}.npz").is_file()), None)


def save_seen(path: Path, seen: torch.Tensor):
    b = seen.cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, bits=np.packbits(b), n=np.int64(len(b)))
    tmp.replace(path)


def load_seen(path: Path, device) -> torch.Tensor:
    with np.load(path) as z:
        return torch.from_numpy(np.unpackbits(z["bits"])[: int(z["n"])].astype(bool)).to(device)


def _save(path: Path, arr: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.npy")
    np.save(tmp, arr)
    tmp.replace(path)


# ------------------------------------------------------------------------------------------------ scoring
def scorers(view, dataset: str, wrapper):
    """(unmasked, masked) metric functions (pred, gt, mask) -> {psnr, ssim, lpips}: Shape of Motion's masked classes,
    except Panoptic's unmasked cell, the run's own D3DGS protocol (`view.photometric()`, full frame)."""
    som = wrapper("som").photometric(protocol.default_device())
    if protocol.protocol_dataset(dataset) != "panoptic":
        return som, som
    return view.photometric(), som


def photo_record(S, cam, gt, img, cov, fid, colors_of, seen_of, unmasked, masked) -> dict:
    """One scored view: per texture (its channels at `colors_of[name]`), the all-faces variants and, given its seen
    faces, the same with the pixels of unseen faces excluded."""
    valid, fg = S.valid(cam), S.fg(cam)
    dev = gt.device
    vm = torch.ones(cam.wh[1], cam.wh[0], device=dev) if valid is None else torch.from_numpy(valid).to(dev).float()
    fgm = None if fg is None else torch.from_numpy(fg).to(dev).float()
    rec = {"t": cam.t, "cam": cam.cam, "coverage": float((cov.float() * vm).sum() / vm.sum().clamp_min(1))}
    for tname, cidx in colors_of.items():
        seen = seen_of.get(tname)
        pred = img[..., cidx:cidx + 3].clamp(0, 1)
        r = rec[tname] = {"unmasked": unmasked(pred, gt, vm)}
        if fgm is not None and float((vm * fgm).sum()) > 0:
            r["masked"] = masked(pred, gt, vm * fgm)
        if seen is not None and seen.shape[0] > 0:
            unseen = cov & ~seen[fid.clamp_min(0)]
            keep = (~unseen).float()
            r["unseen_frac"] = float((unseen.float() * vm).sum() / vm.sum().clamp_min(1))
            if float((vm * keep).sum()) > 0:
                r["unmasked_seen"] = masked(pred, gt, vm * keep)
            if fgm is not None and float((vm * fgm * keep).sum()) > 0:
                r["masked_seen"] = masked(pred, gt, vm * fgm * keep)
    return rec


def summarize(recs) -> dict:
    """Per texture and variant the mean of each metric over the views (math.fsum) and their count; unseen_frac and
    coverage means."""
    out = {}
    for tname in ("tex_frame", "tex_fixed"):
        for var in VARIANTS:
            vals = [r[tname][var] for r in recs if tname in r and var in r[tname]]
            if vals:
                out.setdefault(tname, {})[var] = {k: math.fsum(v[k] for v in vals) / len(vals) for k in vals[0]} | {
                    "views": len(vals)}
        uf = [r[tname]["unseen_frac"] for r in recs if tname in r and "unseen_frac" in r[tname]]
        if uf:
            out.setdefault(tname, {})["unseen_frac"] = sum(uf) / len(uf)
    cov = [r["coverage"] for r in recs]
    out["coverage"] = sum(cov) / len(cov) if cov else None
    return out


@torch.no_grad()
def score(S, mesh, tex: dict, seen: dict, unmasked, masked, near: float) -> dict:
    """Every scored view of the protocol, in its file's order: {view: [record, ...]}."""
    dev = mesh.device
    fixed = None if "fixed" not in tex else from_u8(tex["fixed"], dev)
    out = {}
    for name, recs in protocol.views(S.dataset, S.scene)["views"].items():
        cams = [protocol.cam_of(r) for r in recs]
        if not protocol.scored(S.dataset, cams, name):
            continue
        out[name] = []
        for cam in cams:
            if not S.has_image(cam) or mesh.num_faces == 0:
                continue
            t = cam.t
            nf = mesh.num_faces
            zero = torch.zeros(nf, 3, device=dev)
            frame = None if "frame" not in tex else from_u8(tex["frame"][t], dev)
            attrs = torch.cat([frame if frame is not None else zero, fixed if fixed is not None else zero], 1)
            w2c, K = protocol.tensors(cam, dev)
            r = rasterize(mesh.verts(t), mesh.faces, w2c, K, cam.wh, near, face_attrs=attrs, need_normal=False)
            gt = torch.from_numpy(S.image(cam).copy()).to(dev).float() / 255
            colors_of = {k: i for k, i in (("tex_frame", 0), ("tex_fixed", 3)) if k[4:] in tex}
            seen_of = {"tex_frame": seen["frame"][t] if "frame" in seen else None,
                       "tex_fixed": seen.get("fixed")}
            out[name].append(photo_record(S, cam, gt, r["face_attrs"], r["coverage"], r["fid"], colors_of, seen_of,
                                          unmasked, masked))
    return out


def table_cells(dataset: str, aggregate: dict) -> dict:
    """The cells the paper's tables print: per texture `mesh_tex_<name>` {full, masked} {psnr, ssim, lpips}, from the
    dataset's table variants (seen-excluded on Kubric, iPhone, NVIDIA; all faces, near-culled, on Panoptic)."""
    full, mk = TABLE_VARIANTS.get(protocol.protocol_dataset(dataset), TABLE_DEFAULT)
    out = {"variants": {"full": full, "masked": mk}}
    for tname in ("tex_fixed", "tex_frame"):
        a = (aggregate or {}).get(tname)
        if a:
            out[f"mesh_{tname}"] = {"full": _metrics(a.get(full)), "masked": _metrics(a.get(mk))}
    return out


def _metrics(rec):
    return None if rec is None else {k: rec[k] for k in ("psnr", "ssim", "lpips")}


def _mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float)) and math.isfinite(x)]
    return sum(xs) / len(xs) if xs else None


def evaluate_views(S, mesh, view, wrapper, tex: dict, seen: dict, tex_log: dict) -> dict:
    """The photometric part of paper_main_<mesh>.json, given the textures (`textures`) and their seen faces
    (`seen_masks`): every scored view's summary, the aggregate over them and the table cells."""
    z = eval_near(S)
    near = fit_near(S.dataset) if z is None else z
    unmasked, masked = scorers(view, S.dataset, wrapper)
    t0 = time.perf_counter()
    per_view = score(S, mesh, tex, seen, unmasked, masked, near)
    recs = [r for v in per_view.values() for r in v]
    aggregate = summarize(recs) if recs else None
    return {"protocol": "paper_v1-near" if z is not None else "paper_v1", "near": near, "fit_near": fit_near(S.dataset),
            "views": list(per_view), "aggregate": aggregate,
            "per_view": {n: summarize(v) for n, v in per_view.items() if v},
            "table": table_cells(S.dataset, aggregate), "textures": tex_log,
            "metric_classes": ("unmasked: Dynamic 3D Gaussians' calc_psnr / calc_ssim + LPIPS-VGG, full frame; masked: "
                               "Shape of Motion's mPSNR / mSSIM / mLPIPS-alex" if S.dataset == "panoptic" else
                               "Shape of Motion's mPSNR / mSSIM / mLPIPS-alex with the mask, every cell"),
            "holes": "black", "score_seconds": round(time.perf_counter() - t0, 1)}
