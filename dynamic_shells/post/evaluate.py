# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""`RUN/eval/gauss.json`: the gaussians scored on the dataset's held-out views with its protocol, for
each renderer the run has, plus its tracking; written once for both upstreams against the run's view.

Protocols (the view's `protocol`):
- som-iphone: SoM's evaluate_iphone.py NV, the val split, the render quantized to 8 bits as its PNGs, the
  covisible mask, SoM's mPSNR/mSSIM/mLPIPS-alex; tracking from SoM's keypoint protocol;
- som-nvidia: SoM's Validator, the val split, valid x covisible, fg and bg apart;
- d3dgs-heldout: the stock D3DGS camera/metric protocol, cameras 0/10/15/30 x every frame, full frame, their calc_psnr /
  calc_ssim, LPIPS-VGG, deterministic; both renderers cull Gaussian centres at the mesh protocol's Panoptic near plane
  (0.15 x scene radius; `gauss_near_frac=0`: no near culling of the Gaussians); "theirs" always, "own" when the run
  trained with rendering.ours;
- movif-tracks: no held-out views; tracking from the GT tracks.
Aggregates are the plain mean of per-view values, as both upstreams' scripts average them.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
from loguru import logger as guru

from dynamic_shells.post import metrics
from dynamic_shells.post.view import run_label, write_json

FORMAT = "ds-eval/1"
METRICS = ("psnr", "ssim", "lpips")


def summary(records: list[dict]) -> dict | None:
    """Mean of each metric over `records` (math.fsum, as the stock D3DGS script), and their count."""
    if not records:
        return None
    return {**{m: math.fsum(r[m] for r in records) / len(records) for m in METRICS}, "views": len(records)}


def _deterministic(on: bool):
    if on:  # the stock D3DGS protocol's settings
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
    else:
        torch.use_deterministic_algorithms(False)


def camera_group(cam: str) -> str:
    """The camera a view belongs to: a Panoptic id as is, an iPhone val frame `1_00123` its rig index."""
    return cam.split("_")[0]


def gaussian_eval_near(view, frac: float | None = None) -> tuple[float | None, dict]:
    """Panoptic Gaussian-eval cull plane, matching the mesh protocol; zero disables the optional cull."""
    frac = metrics.EVAL_NEAR_FRAC.get(view.dataset) if frac is None else float(frac)
    if frac is not None and frac < 0:
        raise ValueError(f"gaussian near fraction must be >= 0, got {frac}")
    if not frac:
        return None, {"near": None, "rule": "off"}
    base = float(getattr(view.model, "mesh_near", 0.0))
    radius = metrics.scene_radius(view)
    near = max(base, frac * radius)
    return near, {"near": near, "rule": f"max(mesh_near, {frac} x scene_radius)", "mesh_near": base,
                  "scene_radius": radius, "frac": frac}


@torch.no_grad()
def score_renderer(view, cams, renderer: str, score, clips=None, near: float | None = None) -> dict:
    """Every view of `cams` (flat list) rendered by `renderer` and scored: records, aggregate, fg, bg, per camera."""
    quantize = view.protocol.get("quantize", False)
    records, fg_rec, bg_rec = [], [], []
    for i, cam in enumerate(cams):
        shot = view.shot(cam)
        pred = view.render(cam, renderer, need_depth=False, **({"near": near} if near is not None else {}))["img"]
        if quantize:  # SoM's Validator writes (img * 255).astype(uint8) PNGs, which evaluate_iphone.py reads
            pred = torch.from_numpy((pred.cpu().numpy() * 255).astype(np.uint8)).to(shot.img.device) / 255.0
        values = score(pred, shot.img, shot.valid)
        if any(not math.isfinite(v) for v in values.values()):
            raise ValueError(f"non-finite metric at frame {cam.t}, camera {cam.cam}")
        records.append({"frame": cam.t, "camera": cam.cam, **values})
        if shot.fg is not None and view.protocol["name"] == "som-nvidia":
            for rec, mask in ((fg_rec, shot.valid * shot.fg), (bg_rec, shot.valid * (1 - shot.fg))):
                if float(mask.sum()) > 0:
                    rec.append(score(pred, shot.img, mask))
        if clips is not None:
            clips.setdefault(camera_group(cam.cam), []).append(
                (torch.cat([shot.img, pred.clamp(0, 1)], 1) * 255).round().byte().cpu().numpy())
        if (i + 1) % 50 == 0:
            guru.info(f"[evaluate] {renderer} {i + 1}/{len(cams)}")
    groups = sorted({camera_group(r["camera"]) for r in records}, key=lambda c: (len(c), c))
    return {"aggregate": summary(records), "fg": summary(fg_rec), "bg": summary(bg_rec),
            "per_camera": {g: summary([r for r in records if camera_group(r["camera"]) == g]) for g in groups},
            "records": records}


def evaluate(view, out: Path | None = None, *, frames=None, cameras=None, videos: bool = False,
             gauss_near_frac: float | None = None) -> dict:
    """Write and return `out`; Panoptic defaults to the mesh protocol's 0.15 x scene-radius Gaussian near cull.

    `frames`, `cameras` subset eval views; `gauss_near_frac=0`: no near culling of the Gaussians.
    """
    out = Path(out or view.path / "eval" / "gauss.json")
    proto, notes, tic = dict(view.protocol), [], time.perf_counter()
    per_frame = view.cameras("eval", frames)
    cams = [c for f in per_frame for c in f if cameras is None or c.cam in {str(x) for x in cameras}]
    near, near_record = gaussian_eval_near(view, gauss_near_frac)
    doc = {"format": FORMAT, "run": run_label(view), "upstream": view.upstream, "dataset": view.dataset,
           "scene": view.scene, "step": view.step,
           "protocol": {"name": proto["name"], "split": proto["split"],
                        "frames": sorted({c.t for c in cams}), "cameras": sorted({c.cam for c in cams}),
                        "mask": proto["mask"], "lpips_net": proto["lpips_net"],
                        "gaussian_near": near_record},
           "nvs": None, "tracking": None, "notes": notes}
    if cams:
        torch.set_float32_matmul_precision(proto.get("matmul_precision", "highest"))
        _deterministic(proto.get("deterministic", False))
        score = view.photometric()
        clips = {} if videos else None
        nvs = {"headline": proto["headline"]}
        for renderer in proto["renderers"]:
            nvs[renderer] = score_renderer(view, cams, renderer, score,
                                           clips if renderer == proto["headline"] else None, near)
            a = nvs[renderer]["aggregate"]
            guru.info(f"[evaluate] {renderer}: psnr {a['psnr']:.4f} ssim {a['ssim']:.4f} lpips {a['lpips']:.4f} "
                      f"over {a['views']} views")
        if proto.get("deterministic"):
            torch.use_deterministic_algorithms(True, warn_only=True)
        doc["nvs"] = nvs
        if clips:
            write_videos(out.parent / "videos", clips)
    else:
        notes.append("nvs: no held-out views in this dataset")
    try:
        doc["tracking"] = view.tracking()
    except Exception as e:  # noqa: BLE001  (a failed tracking eval must not lose the NV scores)
        guru.warning(f"tracking failed: {type(e).__name__}: {e}")
        notes.append(f"tracking: {type(e).__name__}: {str(e)[:300]}")
    if doc["tracking"] is None and not any(n.startswith("tracking") for n in notes):
        notes.append(f"tracking: {view.dataset} has no tracking ground truth")
    doc["seconds"] = round(time.perf_counter() - tic, 1)
    write_json(out, doc)
    guru.info(f"[evaluate] wrote {out}")
    return doc


def write_videos(directory: Path, clips: dict) -> None:
    """One mp4 per camera group: GT | render [| mesh] per view, in view order."""
    import imageio.v2 as imageio

    directory.mkdir(parents=True, exist_ok=True)
    for group, images in clips.items():
        path = directory / (f"cam{int(group):02d}.mp4" if group.isdigit() else f"cam{group}.mp4")
        tmp = path.with_name(f".{path.name}.tmp.mp4")
        imageio.mimwrite(tmp, images, fps=30, quality=8, macro_block_size=8)
        tmp.replace(path)
