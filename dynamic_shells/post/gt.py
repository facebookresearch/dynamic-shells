# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""MOVi-F ground-truth metrics, numpy only: a mesh's depth and normal maps against the GT maps, and
3D tracks against the GT tracks by the movif-v1 protocol.

    map_errors(mesh_depth, mesh_normal, gt_depth, gt_normal, mask) -> {depth_absrel, depth_med, depth_delta_1.05,
        normal_mean_deg, normal_med_deg, normal_pct30, coverage, pixels}
    track_metrics(pred_xyz, tracks[, pred_vis]) -> movif-v1 per-scene scores

Inputs are numpy arrays or torch tensors. The maps must be pixel-aligned with the GT (render at
`som_wrapper.movif.MovifGT.cam(t)`, which handles the GT's +0.25 px raster offset). `track_metrics` is movif-bench's
`bench/metrics.py:score_scene`, ported line for line, so its numbers match movif-bench's.
"""
import numpy as np

DELTAS = {"d5": 0.05, "d10": 0.10}  # Kubric units, strict <
PX = np.array([1, 2, 4, 8, 16])  # 2D thresholds, raster pixels
SPLITS = ("all", "visible", "occluded", "moving")


def _np(x, dtype=None):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x) if dtype is None else np.asarray(x, dtype)


def _mean(x):
    return float(np.mean(x)) if np.size(x) else float("nan")


def map_errors(mesh_depth, mesh_normal, gt_depth, gt_normal, mask) -> dict:
    """Errors of a rendered (H, W) depth (z, 0 = no hit) and (H, W, 3) normal against the GT ones (same camera frame and
    units), over the `mask` pixels with a valid GT depth that the mesh covers. Depth errors are relative to the GT z
    (unitless, so independent of the run's scale); normal angles are unsigned (a mesh's winding is arbitrary). Fractions
    in [0, 1]; NaN when no pixel is covered."""
    md, gd = _np(mesh_depth, np.float64), _np(gt_depth, np.float64)
    mn, gn = _np(mesh_normal, np.float64), _np(gt_normal, np.float64)
    want = _np(mask).astype(bool) & np.isfinite(gd) & (gd > 0)
    hit = want & np.isfinite(md) & (md > 0) & np.isfinite(mn).all(-1)
    out = {"coverage": float(hit.sum() / want.sum()) if want.any() else float("nan"), "pixels": int(want.sum())}
    rel = np.abs(md[hit] - gd[hit]) / gd[hit]
    ratio = np.maximum(md[hit] / gd[hit], gd[hit] / md[hit])
    cos = np.abs(np.sum(mn[hit] * gn[hit], -1)) / np.maximum(
        np.linalg.norm(mn[hit], axis=-1) * np.linalg.norm(gn[hit], axis=-1), 1e-12)
    ang = np.degrees(np.arccos(np.clip(cos, 0.0, 1.0)))
    out.update({"depth_absrel": _mean(rel), "depth_med": float(np.median(rel)) if rel.size else float("nan"),
                "depth_delta_1.05": _mean(ratio < 1.05), "normal_mean_deg": _mean(ang),
                "normal_med_deg": float(np.median(ang)) if ang.size else float("nan"), "normal_pct30": _mean(ang < 30)})
    return out


def track_metrics(pred_xyz, tracks, pred_vis=None) -> dict:
    """movif-v1 scores of one scene: `pred_xyz` (N, T, 3) and the GT `tracks` {query (N, 3) [t, x, y] raster,
    xyz (N, T, 3), uv (N, T, 2) raster, vis, moving (N, T) bool, K (3, 3), w2c (T, 4, 4)} in one world frame (Kubric's
    for the benchmark's units: `MovifGT.score`). All pairs (query n, t') with t' != t_q(n): 3D EPE and delta < 5 / 10 cm
    (strict, in %) on all / visible / occluded / moving, as `epe_<split>`, `d5_<split>`, `d10_<split>`, `n_<split>`; 2D
    (TAP-Vid, projected with the GT cameras) `davg` over visible targets, plus `aj` and `oa` given `pred_vis` (N, T);
    `finite`. Empty splits score NaN."""
    xyz, uv = _np(tracks["xyz"]), _np(tracks["uv"])
    gvis, moving = _np(tracks["vis"]).astype(bool), _np(tracks["moving"]).astype(bool)
    queries, K, w2c = _np(tracks["query"]), _np(tracks["K"]), _np(tracks["w2c"])
    N, T = gvis.shape
    pred = _np(pred_xyz)
    assert pred.shape == (N, T, 3), (pred.shape, (N, T, 3))
    pred = pred.astype(np.float64)
    ev = np.arange(T) != np.round(queries[:, :1]).astype(int)  # (N,T): every t' != t_q
    m = {"finite": bool(np.isfinite(pred).all())}
    err = np.linalg.norm(pred - xyz, axis=-1)
    for split, mask in (("all", ev), ("visible", ev & gvis), ("occluded", ev & ~gvis), ("moving", ev & moving)):
        e = err[mask]
        m[f"n_{split}"] = int(e.size)
        m[f"epe_{split}"] = _mean(e)
        for name, d in DELTAS.items():
            m[f"{name}_{split}"] = 100 * _mean(e < d)

    # 2D, TAP-Vid style (compute_tapvid_metrics, strided query mode); behind the camera is a miss
    cam = np.einsum("tij,ntj->nti", w2c[:, :3, :3], pred) + w2c[:, :3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        p = cam @ K.T
        d2 = np.where(cam[..., 2] > 0, np.linalg.norm(p[..., :2] / p[..., 2:] - uv, axis=-1), np.inf)
    within = d2[..., None] < PX  # (N,T,len(PX))
    tgt = ev & gvis
    m["n_2d"] = int(tgt.sum())
    m["davg"] = 100 * _mean(within[tgt])  # equal denominators, so this is the mean over thresholds
    if pred_vis is not None:
        pvis = _np(pred_vis).astype(bool)
        assert pvis.shape == (N, T), pvis.shape
        m["oa"] = 100 * _mean((pvis == gvis)[ev])
        tp = (within & (gvis & pvis)[..., None])[ev].sum(0)
        fp = ((~within | ~gvis[..., None]) & pvis[..., None])[ev].sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            m["aj"] = 100 * float(np.mean(tp / (tgt.sum() + fp)))
    return m
