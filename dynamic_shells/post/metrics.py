# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""`RUN/eval/mesh_<name>.json`: one stored mesh posed at every frame and measured, the same keys on
every dataset (null where a key does not apply, with the reason in `notes`).

- size: verts, faces, components (its `vert_cluster` labels), components_fg, welded_fg (the share of fg-hosted
  vertices whose component also holds bg ones), boundary_frac (edges with one face);
- shape, per frame: smooth_* = 1 - |cos| of manifold-edge dihedrals, crease_frac = share folded > 60 degrees;
- temporal: foreground-face flip share, exact atan2 jump30, and local-bulge RMS by temporal frequency band;
- floor (Panoptic): the floor/2 plane and slab-thickness score over normal-aligned rays;
- consistency, per frame: |mesh raster z - gaussian render z| at the train cameras, whole frame and fg
  (`depth_agreement`);
- appearance: the textured mesh (RUN/textures/<name>/faces_rgb.npy) on the train and eval views with the
  dataset's metric classes and mask, holes black;
- tracking: the gaussians' tracking protocol with the mesh in their place (iPhone keypoints, MOVi-F GT);
- gt (MOVi-F): depth and normal error against the GT maps, per frame;
- cost: the extraction's seconds and peak GPU memory, from the mesh's meta.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from dynamic_shells.milo import raster
from dynamic_shells.milo.extract import depth_agreement
from dynamic_shells.milo.texture import texture_path
from dynamic_shells.post import floor as floor_metric, temporal
from dynamic_shells.post.view import run_label, write_json

FORMAT = "ds-mesh-eval/1"
NAN = float("nan")
QUANTILE_MAX = 1 << 24  # torch.quantile refuses larger inputs
SHAPE = ("smooth_mean", "smooth_med", "smooth_p90", "crease_frac")
CONSISTENCY = ("depth_med", "depth_p90", "coverage", "depth_med_fg", "coverage_fg")
#: The evaluation's mesh near plane per dataset, as a fraction of the scene radius (`scene_radius`). Panoptic's cameras
#: sit in the reconstructed dome, and the faces of a camera's own housing, meshed just past the 0.2 m kernel cull
#: (`mesh_near`), can cover half of a held-out view. 0.15 (about 0.5 m on Panoptic) clears the housings and stays
#: well short of the subject. Evaluation only, for every method's mesh;
#: training and the texture fit keep `mesh_near`.
EVAL_NEAR_FRAC = {"panoptic": 0.15}


@torch.no_grad()
def boundary_fraction(faces) -> float:
    """Share of distinct edges with one face (a rim). A marched surface is legitimately open, so read it against
    another run of the same scene, never as an absolute."""
    if faces.numel() == 0:
        return NAN
    e = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    counts = torch.unique(e.amin(1) * (int(faces.max()) + 1) + e.amax(1), return_counts=True)[1]
    return int((counts == 1).sum()) / counts.numel()


def quantile(x, q: float) -> float:
    """`x.quantile(q)`, also above the `QUANTILE_MAX` elements torch refuses (a large mesh's face pairs)."""
    n = x.numel()
    if n <= QUANTILE_MAX:
        return float(x.quantile(q))
    s, r = x.flatten().sort().values, q * (n - 1)
    lo = int(r)
    return float(s[lo].lerp(s[min(lo + 1, n - 1)], r - lo))


@torch.no_grad()
def smoothness(verts, faces) -> dict:
    """Over `raster.manifold_edge_cos`'s face pairs: `smooth_*` of `1 - |cos|`, and `crease_frac`, the share
    folded more than 60 degrees."""
    out = {"smooth_mean": NAN, "smooth_med": NAN, "smooth_p90": NAN, "crease_frac": NAN, "pairs": 0}
    if faces.shape[0] < 2:
        return out
    cos = raster.manifold_edge_cos(verts, faces)[2]
    if cos.numel() == 0:
        return out
    d = 1.0 - cos.abs().clamp(max=1.0)
    return {"smooth_mean": float(d.mean()), "smooth_med": float(d.median()), "smooth_p90": quantile(d, 0.9),
            "crease_frac": float((cos.clamp(-1, 1).acos() > math.radians(60)).float().mean()),
            "pairs": int(cos.numel())}


def components(binding) -> dict:
    """The mesh's components (its `vert_cluster` labels), how many hold a vertex a fg gaussian hosts, and
    `welded_fg`: the share of those vertices in a component bg vertices share too."""
    labels = binding.vert_cluster
    if labels is None:
        return {"components": 0, "components_fg": 0, "welded_fg": NAN}
    real = labels >= 0
    fg = (binding.pivot_gauss[binding.edge] < binding.num_fg).any(dim=1) & real
    has_fg, has_bg = (torch.zeros(int(labels.max()) + 1, dtype=torch.bool, device=labels.device) for _ in range(2))
    has_fg[labels[fg]] = True
    has_bg[labels[real & ~fg]] = True
    return {"components": int(labels[real].unique().numel()), "components_fg": int(has_fg.sum()),
            "welded_fg": float((has_fg & has_bg)[labels[fg]].float().mean()) if bool(fg.any()) else NAN}


def cluster_colors(labels):
    """(N,) component id -> (N, 3) RGB in [0, 1], a function of the id alone, -1 grey."""
    i = labels.clamp_min(0).double()
    h = (i * 0.618033988749895) % 1.0
    s = (0.55 + 0.45 * ((i * 0.7548776662) % 1.0))[:, None]
    v = (0.75 + 0.25 * ((i * 0.5698402910) % 1.0))[:, None]
    k = (h.new_tensor([5.0, 3.0, 1.0]) + h[:, None] * 6) % 6
    rgb = v - v * s * (k.minimum(4 - k)).clamp(0, 1)
    rgb[labels < 0] = 0.6
    return rgb.float()


def _mean(xs):
    xs = [x for x in xs if x is not None and isinstance(x, (int, float)) and math.isfinite(x)]
    return sum(xs) / len(xs) if xs else None


def textured(view, name: str, binding):
    """RUN/textures/<name>/faces_rgb.npy on the device, or None with the reason."""
    path = Path(texture_path(str(view.path), name))
    if not path.is_file():
        return None, f"appearance: no {path.relative_to(view.path)} (scripts.texture RUN {name})"
    colors = torch.from_numpy(np.load(path)).to(binding.faces.device)
    if colors.shape != (binding.num_faces, 3):
        return None, f"appearance: {path.name} has {colors.shape[0]} faces, the mesh {binding.num_faces}"
    return colors, None


def texture_bg_pose(view, name: str) -> str | None:
    """The `bg_pose` RUN/textures/<name>/fit.json was fit under; "per-frame" on D3DGS when fit.json does not record
    it."""
    fit = Path(texture_path(str(view.path), name)).with_name("fit.json")
    try:
        doc = json.loads(fit.read_text())
    except (OSError, ValueError):
        doc = {}
    return doc.get("bg_pose", "per-frame" if view.upstream == "d3dgs" else None)


@torch.no_grad()
def scene_radius(view) -> float:
    """1.1 x the largest distance of a camera centre (frame 0, train and held-out) from their mean: the scene extent
    3DGS and D3DGS derive from their cameras."""
    centres = []
    for split in ("train", "eval"):
        try:
            frame = view.cameras(split, [0])[0]
        except (KeyError, ValueError):
            continue
        centres += [-(cam.w2c[:3, :3].T @ cam.w2c[:3, 3]) for cam in frame]
    c = torch.stack(centres).double()
    return 1.1 * float((c - c.mean(0)).norm(dim=1).max())


def eval_near(view) -> tuple[float, dict]:
    """The evaluation renders' near plane: `mesh_near`, or `EVAL_NEAR_FRAC[dataset]` x `scene_radius` if farther;
    -> (near, its record for the json)."""
    base = float(getattr(view.model, "mesh_near", raster.NEAR_EPS))
    frac = EVAL_NEAR_FRAC.get(view.dataset)
    if frac is None:
        return base, {"near": base, "rule": "mesh_near"}
    radius = scene_radius(view)
    near = max(base, frac * radius)
    return near, {"near": near, "rule": f"max(mesh_near, {frac} x scene_radius)", "mesh_near": base,
                  "scene_radius": radius}


@torch.no_grad()
def appearance(view, posed, faces, colors, split: str, frames=None, near: float | None = None, uvt=None) -> dict | None:
    """The textured mesh on `split`'s views: mean per-view psnr, ssim, lpips (holes black) and coverage, with the
    mask valid x covisible, binarized; `per_camera`: the mean psnr per camera id.
    `near`: the faces' cull plane (default `mesh_near`). `uvt`: a `milo.uvtex.UVTexture` its faces sample instead.
    """
    from dynamic_shells.milo import uvtex

    score = view.photometric()
    near = getattr(view.model, "mesh_near", raster.NEAR_EPS) if near is None else near
    prepared = None if uvt is None else uvt.all_faces(faces.shape[0])
    rec, cams_of = [], []
    for cams in view.cameras(split, frames):
        for cam in cams:
            shot = view.shot(cam, mask="valid*covisible")
            if uvt is None:
                out = raster.render(posed(cam.t), faces, cam.w2c, cam.K, cam.wh, antialias=False, need_normal=False,
                                    face_attrs=colors, near=near)
                img, cov = out["face_attrs"], out["coverage"]
            else:
                img, cov = uvtex.render(posed(cam.t), faces, cam.w2c, cam.K, cam.wh, colors, uvt, near, prepared)
            v = shot.valid > 0.5
            if not bool(v.any()):
                continue
            rec.append({**score(img.clamp(0, 1), shot.img, v.float()),
                        "coverage": float((cov & v).sum() / v.sum())})
            cams_of.append(cam.cam)
    if not rec:
        return None
    per_cam = {c: math.fsum(r["psnr"] for r, k in zip(rec, cams_of) if k == c) / cams_of.count(c)
               for c in dict.fromkeys(cams_of)} if "psnr" in rec[0] else {}
    camera = ({"per_camera_psnr": per_cam, "worst_camera_psnr": min(per_cam.values())}
              if split == "eval" and len(per_cam) > 1 else {})
    return {k: math.fsum(r[k] for r in rec) / len(rec) for k in rec[0]} | {"views": len(rec)} | camera


@torch.no_grad()
def mesh_eval(view, name: str, out: Path | None = None, *, cam_stride: int | None = None,
              appearance_split: tuple[str, ...] = ("train", "eval")) -> dict:
    """Measure RUN/meshes/<name>.npz and write `out` (default RUN/eval/mesh_<name>.json). `cam_stride`: every
    k-th train camera of a frame for the depth agreement (default 1 on SoM, 9 on Panoptic's 27)."""
    from dynamic_shells.milo.texture import PosedMesh

    out = Path(out or view.path / "eval" / f"mesh_{name}.json")
    tic, notes = time.perf_counter(), []
    T = view.num_frames
    doc = {"format": FORMAT, "run": run_label(view), "mesh": name, "method": None, "frames": list(range(T)),
           "upstream": view.upstream, "dataset": view.dataset, "scene": view.scene, "step": view.step,
           "bg_pose": getattr(view, "bg_pose", None),
           "size": None, "shape": None, "temporal": None, "floor": None, "consistency": None,
           "appearance": None, "tracking": None, "gt": None,
           "cost": None, "per_frame": {}, "ok": False, "seconds": None, "notes": notes}
    try:
        binding = view.mesh(name)
    except (OSError, ValueError) as e:
        notes.append(f"mesh: {e}")
        return _finish(doc, out, tic)
    meta = binding.meta or {}
    doc["method"] = meta.get("method") or ("live" if name == "live" else "cluster" if meta.get("cluster") else None)
    doc["cost"] = {"extract_seconds": meta.get("seconds_total", _total(meta.get("seconds"))),
                   "peak_gpu_mem_mb": meta.get("peak_gpu_mem_mb")}
    if doc["cost"]["extract_seconds"] is None:
        notes.append("cost: no extraction record in the mesh's meta (live is training's own mesh)")
    faces = binding.faces
    doc["size"] = {"verts": binding.num_verts, "faces": binding.num_faces, **components(binding),
                   "boundary_frac": boundary_fraction(faces)}
    if binding.num_faces == 0:
        notes.append("mesh: empty (0 faces)")
        return _finish(doc, out, tic)
    near, doc["eval_near"] = eval_near(view) if raster.available() else (None, None)
    stride = cam_stride or (9 if view.upstream == "d3dgs" else 1)
    posed = PosedMesh(view.model, binding, binding.faces.device)
    have_raster = raster.available()
    if not have_raster:
        notes.append("consistency, appearance, gt: no nvdiffrast on this host")
    gt = view.ground_truth()
    per = {k: [] for k in ("finite", "extent", *SHAPE, *CONSISTENCY,
                           *(("gt_depth_med", "gt_normal_mean_deg", "gt_coverage") if gt is not None else ()))}
    gt_frames = []
    flicker = temporal.Flicker(faces, temporal.foreground_faces(binding))
    pulse = temporal.PulseBands(faces, temporal.foreground_vertices(binding), ring=8)  # the full-mesh 8-ring
    for t in range(T):
        verts = posed(t)
        flicker.update(verts)
        pulse.update(verts)
        finite = bool(torch.isfinite(verts).all())
        per["finite"].append(finite)
        per["extent"].append(float((verts.max(0).values - verts.min(0).values).norm()))
        sm = smoothness(verts, faces)
        for k in SHAPE:
            per[k].append(sm[k])
        if not have_raster:
            continue
        whole, fgs = [], []
        for cam in view.cameras("train", [t])[0][::stride]:
            md = raster.render(verts, faces, cam.w2c, cam.K, cam.wh, antialias=False, need_normal=False,
                               near=near)["depth"][..., 0]
            gd = view.render(cam)["depth"]
            whole.append(depth_agreement(md, gd))
            fg = view.shot(cam).fg
            if fg is not None:
                fgs.append(depth_agreement(md, gd, mask=fg > 0.5))
        per["depth_med"].append(_mean([d["median_abs"] for d in whole]))
        per["depth_p90"].append(_mean([d["p90_abs"] for d in whole]))
        per["coverage"].append(_mean([d["coverage"] for d in whole]))
        per["depth_med_fg"].append(_mean([d["median_abs"] for d in fgs]) if fgs else None)
        per["coverage_fg"].append(_mean([d["coverage"] for d in fgs]) if fgs else None)
        if gt is not None:
            gt_frames.append(_gt_frame(gt, verts, faces, t))
            for k, src in (("gt_depth_med", "depth_med"), ("gt_normal_mean_deg", "normal_mean_deg"),
                           ("gt_coverage", "coverage")):
                per[k].append(gt_frames[-1].get(src))
    doc["shape"] = {k: _mean(per[k]) for k in SHAPE}
    doc["temporal"] = flicker.summary() | {"pulse": pulse.summary()}
    if view.dataset == "panoptic":
        try:
            doc["floor"] = floor_metric.score(view, binding, posed)
        except Exception as error:  # noqa: BLE001  (the rest of evaluation remains useful and the missing score is loud)
            notes.append(f"floor: {type(error).__name__}: {str(error)[:300]}")
    if have_raster:
        doc["consistency"] = {k: _mean(per[k]) for k in CONSISTENCY} | {"cam_stride": stride}
        colors, why = textured(view, name, binding)
        if colors is None:
            notes.append(why)
        else:
            if (fit := texture_bg_pose(view, name)) != doc["bg_pose"]:
                notes.append(f"appearance: the texture was fit with bg_pose {fit}, and this evaluation poses "
                             f"{doc['bg_pose']}")
            # D3DGS's 27 train cameras a frame: every 5th frame, as the fit
            fr = {"train": range(0, T, 5) if view.upstream == "d3dgs" else None}
            from dynamic_shells.milo.uvtex import UVTexture

            uvt = UVTexture.load(Path(texture_path(str(view.path), name)).parent, device=faces.device)
            if uvt is not None and int(uvt.uv_faces.max()) >= binding.num_faces:
                notes.append("appearance: the UV texture indexes faces this mesh lacks; per-face colours only")
                uvt = None
            # the UV-textured mesh is the product when there is one; its per-face colours are also scored
            doc["appearance"] = {s: appearance(view, posed, faces, colors, s, fr.get(s), near=near, uvt=uvt)
                                 for s in appearance_split}
            if uvt is not None:
                doc["appearance_textured"] = "uv"
                doc["appearance_per_face"] = {s: appearance(view, posed, faces, colors, s, fr.get(s), near=near)
                                              for s in appearance_split}
            if doc["appearance"].get("eval") is None:
                notes.append("appearance.eval: no held-out views in this dataset")
        try:
            doc["tracking"] = view.mesh_tracking(binding, colors)
        except Exception as e:  # noqa: BLE001  (a failed tracking eval must not lose the rest)
            notes.append(f"tracking: {type(e).__name__}: {str(e)[:300]}")
        if gt is not None:
            keys = sorted({k for f in gt_frames for k, v in f.items() if isinstance(v, (int, float))})
            doc["gt"] = {k: _mean([f.get(k) for f in gt_frames]) for k in keys}
    if doc["tracking"] is None and not any(n.startswith("tracking") for n in notes):
        notes.append(f"tracking: none for {view.dataset}")
    if gt is None:
        notes.append(f"gt: no ground-truth geometry for {view.dataset}")
    doc["per_frame"] = {k: v for k, v in per.items() if v}
    doc["ok"] = binding.num_faces > 0 and all(per["finite"])
    return _finish(doc, out, tic)


def _total(seconds) -> float | None:
    return round(sum(seconds.values()), 1) if isinstance(seconds, dict) and seconds else None


def _gt_frame(gt, verts, faces, t) -> dict:
    """`gt.map_errors` of the posed mesh at frame t, rendered at the GT's own raster (`gt.cam(t)`)."""
    from dynamic_shells.post import gt as gt_metrics

    cam = gt.cam(t)
    w2c, K = (torch.as_tensor(x, device=verts.device, dtype=torch.float32) for x in (cam.w2c, cam.K))
    out = raster.render(verts, faces, w2c, K, cam.wh, antialias=False, need_normal=True)
    depth, normal = out["depth"][..., 0], out["normal"]
    g_depth, g_normal = gt.depth(t), gt.normal(t)
    mask = (gt.seg(t) > 0) & (g_depth > 0)
    return gt_metrics.map_errors(depth, normal, g_depth, g_normal, mask)


def _finish(doc: dict, out: Path, tic: float) -> dict:
    doc["seconds"] = round(time.perf_counter() - tic, 1)
    write_json(out, doc)
    return doc
