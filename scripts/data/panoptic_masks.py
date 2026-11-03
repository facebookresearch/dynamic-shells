# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Panoptic's held-out foreground masks, which the dataset lacks: the visual hull of the 27 training cameras' segs,
carved per frame and ray-cast into the held-out cameras 0/10/15/30. The masked mesh metrics of the paper's evaluation
read them (`python -m scripts.evaluate main`). No reconstruction is involved: only the dataset's segs and calibration.

    python -m scripts.data.panoptic_masks SCENE [SCENE ...] [--out ROOT] [--frames 0,75] [--miss 0] [--validate]

Per frame t: a 4 cm grid over the room box (centre (0, -1.5, 0), half-extents (3.3, 1.9, 3.3), which holds every
Panoptic foreground); a voxel is kept when at least 8 training cameras see it and all of them but `--miss` (default 0:
strict carving) project it inside their seg; then a 1 cm grid over the coarse hull's box, carved the same way. A
held-out pixel is foreground when its ray through the pixel centre hits a kept 1 cm voxel.

Writes, per scene, <scene dir>/heldout_fg/ (or ROOT/<scene>/ with --out): <cam>/<t:06d>.png (0/255), hull/<t:06d>.npz
(the fine grid: origin, voxel, shape, packed occupancy) and hull.json (per-frame boxes and voxel counts, the
parameters, and with --validate a leave-one-camera-out IoU against the training segs: carve without camera c, cast into
c). A rerun redoes the listed frames. A GPU makes it ~5 s a frame.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dynamic_shells.eval import protocol

ROOM_CENTER = np.array([0.0, -1.50, 0.0])
ROOM_HALF = np.array([3.30, 1.90, 3.30])
COARSE, FINE = 0.04, 0.01
MIN_SEEN = 8
VERSION = "hull/1"


def load_cams(S, cams):
    out = []
    for c in cams:
        seg = S.fg(c)
        out.append((torch.tensor(c.w2c_np, dtype=torch.float32), torch.tensor(c.K_np, dtype=torch.float32),
                    torch.from_numpy(seg)))
    return out


def carve(pts, cams, miss, dev):
    """(N,) bool: the kept voxel centres among `pts` (N, 3)."""
    seen = torch.zeros(len(pts), dtype=torch.int16, device=dev)
    fg = torch.zeros(len(pts), dtype=torch.int16, device=dev)
    for w2c, K, seg in cams:
        w2c, K, seg = w2c.to(dev), K.to(dev), seg.to(dev)
        H, W = seg.shape
        x = pts @ w2c[:3, :3].T + w2c[:3, 3]
        z = x[:, 2]
        uv = (x @ K.T)[:, :2] / z.clamp_min(1e-6)[:, None]
        j, i = uv[:, 0].floor().long(), uv[:, 1].floor().long()
        ok = (z > 0.05) & (j >= 0) & (j < W) & (i >= 0) & (i < H)
        seen += ok.to(torch.int16)
        hit = torch.zeros_like(ok)
        hit[ok] = seg[i[ok], j[ok]]
        fg += hit.to(torch.int16)
    return (seen >= MIN_SEEN) & (seen - fg <= miss)


def grid(lo, hi, vox, dev):
    n = np.maximum(np.ceil((hi - lo) / vox).astype(int), 1)
    axes = [torch.arange(k, device=dev, dtype=torch.float32) * vox + float(l) + vox / 2 for k, l in zip(n, lo)]
    g = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return g, n


def hull(cams, miss, dev):
    """The fine occupancy (bool (nx, ny, nz)) and its grid origin (3,), or (None, None) when nothing survives."""
    lo, hi = ROOM_CENTER - ROOM_HALF, ROOM_CENTER + ROOM_HALF
    g, n = grid(lo, hi, COARSE, dev)
    keep = carve(g, cams, miss, dev)
    if not bool(keep.any()):
        return None, None
    k = g[keep]
    flo = (k.min(0).values.cpu().numpy() - 2 * COARSE)
    fhi = (k.max(0).values.cpu().numpy() + 2 * COARSE)
    g, n = grid(flo, fhi, FINE, dev)
    occ = torch.zeros(len(g), dtype=torch.bool, device=dev)
    for s in range(0, len(g), 4_000_000):
        occ[s:s + 4_000_000] = carve(g[s:s + 4_000_000], cams, miss, dev)
    return occ.reshape(*n), flo


def raycast(occ, origin, w2c, K, wh, dev):
    """(H, W) bool: the pixel rays (through the pixel centres) that hit an occupied voxel."""
    W, H = wh
    w2c, K = w2c.to(dev), K.to(dev)
    R, tcw = w2c[:3, :3], w2c[:3, 3]
    C = -R.T @ tcw
    jj, ii = torch.meshgrid(torch.arange(W, device=dev) + 0.5, torch.arange(H, device=dev) + 0.5, indexing="xy")
    d = torch.stack([jj, ii, torch.ones_like(jj)], -1).reshape(-1, 3) @ torch.linalg.inv(K).T
    d = d @ R  # = (R^T d^T)^T
    d = d / d.norm(dim=-1, keepdim=True)
    n = torch.tensor(occ.shape, device=dev)
    lo = torch.tensor(origin, device=dev, dtype=torch.float32)
    hi = lo + n * FINE
    inv = 1.0 / torch.where(d.abs() < 1e-9, torch.full_like(d, 1e-9), d)
    t0 = ((lo - C) * inv)
    t1 = ((hi - C) * inv)
    tn = torch.minimum(t0, t1).max(-1).values.clamp_min(0.05)
    tf = torch.maximum(t0, t1).min(-1).values
    out = torch.zeros(len(d), dtype=torch.bool, device=dev)
    act = torch.nonzero(tf > tn)[:, 0]
    step = FINE * 0.5
    for s in range(0, len(act), 8192):
        a = act[s:s + 8192]
        L = int(torch.ceil(((tf[a] - tn[a]).max()) / step).item()) + 1
        ts = tn[a, None] + torch.arange(L, device=dev)[None] * step
        valid = ts <= tf[a, None]
        p = C + d[a, None] * ts[..., None]
        idx = ((p - lo) / FINE).floor().long()
        inb = valid & (idx >= 0).all(-1) & (idx < n).all(-1)
        idx = idx.clamp(min=torch.zeros(3, dtype=torch.long, device=dev), max=n - 1)
        o = occ[idx[..., 0], idx[..., 1], idx[..., 2]] & inb
        out[a] = o.any(-1)
    return out.reshape(H, W)


def iou(a, b):
    a, b = a.bool(), b.bool()
    u = (a | b).sum().item()
    return (a & b).sum().item() / u if u else float("nan")


def masks(scene: str, root: Path, out: Path, frames=None, miss: int = 0, validate=()) -> dict:
    """Write the masks of `scene` (data `root`) into `out`; -> hull.json's content."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    S = protocol.scene("panoptic", scene, root)
    frames = list(range(S.T)) if frames is None else frames
    by_t, tests = {}, {}
    for c in S.train:
        by_t.setdefault(c.t, []).append(c)
    for c in S.test:
        tests.setdefault(c.t, []).append(c)
    doc_path = out / "hull.json"
    doc = json.loads(doc_path.read_text()) if doc_path.is_file() else {}
    doc.update({"format": VERSION, "scene": scene, "coarse_m": COARSE, "fine_m": FINE, "min_seen": MIN_SEEN,
                "miss": miss, "room_box": [list(ROOM_CENTER - ROOM_HALF), list(ROOM_CENTER + ROOM_HALF)]})
    doc.setdefault("frames", {})
    for t in frames:
        tic = time.time()
        cams = load_cams(S, by_t[t])
        occ, origin = hull(cams, miss, dev)
        rec = {}
        if occ is None:
            rec["empty"] = True
        else:
            idx = torch.nonzero(occ).float()
            lo = (origin + idx.min(0).values.cpu().numpy() * FINE).tolist()
            hi = (origin + (idx.max(0).values.cpu().numpy() + 1) * FINE).tolist()
            rec.update({"box": [lo, hi], "voxels": int(occ.sum())})
            (out / "hull").mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / "hull" / f"{t:06d}.npz", origin=origin, voxel=FINE, shape=np.array(occ.shape),
                                bits=np.packbits(occ.cpu().numpy().reshape(-1)))
        for c in tests.get(t, []):
            m = (raycast(occ, origin, torch.tensor(c.w2c_np, dtype=torch.float32),
                         torch.tensor(c.K_np, dtype=torch.float32), c.wh, dev) if occ is not None
                 else torch.zeros(c.wh[1], c.wh[0], dtype=torch.bool))
            d = out / c.cam
            d.mkdir(parents=True, exist_ok=True)
            Image.fromarray(m.cpu().numpy().astype(np.uint8) * 255).save(d / f"{t:06d}.png", optimize=True)
            rec.setdefault("fg_frac", {})[c.cam] = round(float(m.float().mean()), 5)
        if t in validate:
            ious, self_ious = {}, {}
            for k, c in enumerate(by_t[t]):
                rest = cams[:k] + cams[k + 1:]
                o2, org2 = hull(rest, miss, dev)
                m = raycast(o2, org2, cams[k][0], cams[k][1], c.wh, dev) if o2 is not None else torch.zeros_like(cams[k][2])
                ious[c.cam] = round(iou(m.cpu(), cams[k][2]), 4)
                ms = raycast(occ, origin, cams[k][0], cams[k][1], c.wh, dev)
                self_ious[c.cam] = round(iou(ms.cpu(), cams[k][2]), 4)
            rec["loo_iou"] = ious
            rec["loo_iou_mean"] = round(float(np.nanmean(list(ious.values()))), 4)
            rec["self_iou_mean"] = round(float(np.nanmean(list(self_ious.values()))), 4)
        rec["seconds"] = round(time.time() - tic, 1)
        doc["frames"][str(t)] = rec
        print(scene, t, json.dumps({k: v for k, v in rec.items() if k != "loo_iou"}), flush=True)
    boxes = [r["box"] for r in doc["frames"].values() if "box" in r]
    if boxes:
        doc["fg_union_box"] = [np.min([b[0] for b in boxes], 0).tolist(), np.max([b[1] for b in boxes], 0).tolist()]
    doc["complete"] = all(str(t) in doc["frames"] for t in range(S.T))
    out.mkdir(parents=True, exist_ok=True)
    doc_path.write_text(json.dumps(doc, indent=1))
    return doc


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scenes", nargs="+", help="Panoptic scenes of configs/datasets.yaml")
    p.add_argument("--out", type=Path, help="write ROOT/<scene>/ instead of each scene's heldout_fg/")
    p.add_argument("--data-dir", type=Path, help="the scene's data (one scene; default configs/datasets.yaml's)")
    p.add_argument("--frames", default="", help="comma-separated frames (default every frame)")
    p.add_argument("--miss", type=int, default=0, help="training cameras a voxel may fall outside the seg of")
    p.add_argument("--validate", action="store_true", help="leave-one-camera-out IoU on --validate-frames")
    p.add_argument("--validate-frames", default="0,75,149")
    a = p.parse_args(argv)
    from dynamic_shells.plugin import recipe

    if a.data_dir and len(a.scenes) > 1:
        p.error("--data-dir takes one scene")
    frames = [int(x) for x in a.frames.split(",")] if a.frames else None
    validate = {int(x) for x in a.validate_frames.split(",")} if a.validate else set()
    for s in a.scenes:
        root = a.data_dir or recipe.scene_dir("panoptic", s)
        out = a.out / s if a.out else Path(root) / protocol.HELDOUT_DIR
        doc = masks(s, Path(root), out, frames, a.miss, validate)
        print(f"{s}: {out} ({'complete' if doc['complete'] else 'partial'})")


if __name__ == "__main__":
    main()
