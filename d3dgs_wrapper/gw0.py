# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Frame 0 from Gaussian Wrapping: its fit of a Panoptic scene's frame 0 as Dynamic 3D Gaussians' frame-0 state.

Gaussian Wrapping, run on frame 0 alone, holds a full 3DGS state, not just a mesh:
`RUN/point_cloud/iteration_30000/point_cloud.ply`. This module reads that state, maps it onto Dynamic 3D Gaussians'
`params` dict, and hands it to the tracker, which then tracks frames 1.. as it always does.

What maps one to one, because both codebases use the same activations (GW `scene/gaussian_model.py`
`setup_functions`; D3DGS `train.py:initialize_params`):

| D3DGS key           | GW PLY        | why                                                        |
|---------------------|---------------|------------------------------------------------------------|
| `means3D`           | `x,y,z`       | both are the dataset's world frame (GW trained on the same Panoptic scene dir) |
| `log_scales`        | `scale_0..2`  | both activate with `exp`                                    |
| `logit_opacities`   | `opacity`     | both activate with `sigmoid` (GW's `use_unbounded_opacity` off) |
| `unnorm_rotations`  | `rot_0..3`    | both normalise at use and read wxyz                         |
| `rgb_colors`        | `f_dc_0..2`   | band-0 SH to RGB: `SH_C0 * dc + 0.5`                        |

What the PLY cannot supply, and what we do about it:

- **Segmentation.** GW fits one cloud with no foreground/background split (`use_seg_mask=False`), while every
  D3DGS term keys off `seg_colors[:, 0] > 0.5`. Labels come from the dataset's own `init_pt_cld.npz` (column 6,
  exactly 0/1) by an 8-nearest-neighbour vote, with every Gaussian farther than 5 cm from its nearest labelled
  point counted and reported.
- **Per-camera exposure.** GW trains `_appearance_embeddings` (its `--exposure_compensation`), whose only home is
  `chkpnt*.pth`, not the PLY, so `cam_m`/`cam_c` start at D3DGS's zeros and the frame-0 adaptation phase fits
  them.
- **Higher SH bands** (`f_rest_*`), GW's **`filter_3D`** and its **`gaussian_features_*`** have no D3DGS slot.
  They are read, checked and recorded, never silently dropped: `filter_3D` is the validator below, and the run's
  own mip filter (`rendering.mip`) recomputes the same quantity from frame 0's rig.

Conventions are validated before any training (`validate`), hardest of all by `mip_filter`: our
`dynamic_shells/rendering/mip.py` is a port of GW's `compute_3D_filter`, so recomputing the filter from the
converted means and the Panoptic rig must reproduce the `filter_3D` the PLY carries. A wrong world frame, unit or
camera convention cannot survive that check. `provenance` records every source path, its sha256 and every
decision into the run's `gw0.json`.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: Band-0 spherical-harmonic coefficient: `rgb = SH_C0 * f_dc + 0.5` (3DGS `utils/sh_utils.py`).
SH_C0 = 0.28209479177387814
#: Their `cam_m` / `cam_c` row count (`train.py:initialize_params`, `max_cams`).
MAX_CAMS = 50
#: The PLY properties every 3DGS/GW point cloud carries, in order.
CORE = ("x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2")
TAIL = ("opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")
#: GW extras with no D3DGS slot; read and recorded, never mapped.
EXTRA = re.compile(r"filter_3D|gaussian_features_\d+|base_occupancy_\d+|occupancy_shift_\d+")
#: Legal `f_rest_*` widths: SH degrees 0..3 as (deg + 1)^2 - 1 bands x 3 channels.
SH_REST = (0, 9, 24, 45)
#: The logit a saturated GW opacity (`inverse_sigmoid(1) = +inf`) is brought back to: at float32
#: `sigmoid(30) == sigmoid(inf) == 1.0`, and GW's own finite logits reach about 19, so nothing else moves.
OPACITY_CLAMP = 30.0
#: The layout of GW frame-0 fits under `--gw0-root`:
#: `<root>/<scene>/frame_0000/point_cloud/iteration_<n>/point_cloud.ply`.
FRAME0_PLY = "{scene}/frame_{frame:04d}/point_cloud/iteration_{iteration}/point_cloud.ply"
#: `rendering/mip.py`'s constants, restated here so the validator needs no torch and no model.
PIXEL_TO_SIGMA, SCREEN_SLACK, MIN_DEPTH = 0.2**0.5, 0.15, 0.2


class ConventionError(ValueError):
    """A converted state that does not meet D3DGS's layout or the Panoptic conventions."""


@dataclass
class GwFrame0:
    """One GW point cloud, as read. Arrays are (N, ...) float32 in the PLY's own units and parameterisation."""

    path: str
    sha256: str
    num_gaussians: int
    xyz: np.ndarray  # (N, 3)
    f_dc: np.ndarray  # (N, 3)
    opacity: np.ndarray  # (N, 1) logit
    scale: np.ndarray  # (N, 3) log
    rot: np.ndarray  # (N, 4) wxyz, unnormalised
    sh_rest: int  # the number of f_rest_* properties (dropped)
    extras: dict[str, np.ndarray] = field(default_factory=dict)  # filter_3D, gaussian_features_*, ...
    properties: tuple[str, ...] = ()


# -- reading --------------------------------------------------------------------------------------------------


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _header(path: Path) -> tuple[list[str], int, int]:
    """-> (property names in order, the vertex count, the byte offset of the data)."""
    with open(path, "rb") as f:
        raw = b""
        while b"\nend_header" not in raw:
            block = f.read(1 << 16)
            if not block:
                raise ConventionError(f"{path}: no end_header in the first {len(raw)} bytes; not a PLY")
            raw += block
            if len(raw) > (1 << 22):
                raise ConventionError(f"{path}: no end_header in the first 4 MiB; not a PLY")
    head, _ = raw.split(b"\nend_header", 1)
    offset = len(head) + len(b"\nend_header\n")
    lines = head.decode("ascii", "replace").splitlines()
    if not lines or lines[0].strip() != "ply":
        raise ConventionError(f"{path}: does not start with `ply`")
    if "format binary_little_endian 1.0" not in [x.strip() for x in lines]:
        raise ConventionError(f"{path}: only `format binary_little_endian 1.0` is read; header says "
                              f"{next((x for x in lines if x.startswith('format')), '(no format line)')!r}")
    elements = [x.split() for x in lines if x.startswith("element")]
    if len(elements) != 1 or elements[0][1] != "vertex":
        raise ConventionError(f"{path}: expected exactly one `element vertex N`, got "
                              f"{[' '.join(e) for e in elements]}")
    count = int(elements[0][2])
    props = []
    for x in lines:
        if not x.startswith("property"):
            continue
        t = x.split()
        if len(t) != 3 or t[1] not in ("float", "float32"):
            raise ConventionError(f"{path}: every property must be a scalar float; got {x!r}")
        props.append(t[2])
    return props, count, offset


def read_ply(path) -> GwFrame0:
    """A GW / 3DGS binary point cloud, with its header checked against `CORE`, `TAIL` and `SH_REST`."""
    path = Path(path)
    if not path.is_file():
        raise ConventionError(f"{path}: no such file (the GW per-frame run's frame-0 Gaussians)")
    props, count, offset = _header(path)
    if props[:len(CORE)] != list(CORE):
        raise ConventionError(f"{path}: the first {len(CORE)} properties must be {', '.join(CORE)}; got "
                              f"{', '.join(props[:len(CORE)])}")
    rest = [p for p in props if p.startswith("f_rest_")]
    if len(rest) not in SH_REST:
        raise ConventionError(f"{path}: {len(rest)} f_rest_* properties; SH degree 0-3 means one of {SH_REST}")
    if sorted(rest, key=lambda p: int(p.rsplit("_", 1)[1])) != rest or \
            [int(p.rsplit("_", 1)[1]) for p in rest] != list(range(len(rest))):
        raise ConventionError(f"{path}: f_rest_* must be f_rest_0..f_rest_{len(rest) - 1} in order")
    after = props[len(CORE) + len(rest):]
    if after[:len(TAIL)] != list(TAIL):
        raise ConventionError(f"{path}: after the SH bands the properties must be {', '.join(TAIL)}; got "
                              f"{', '.join(after[:len(TAIL)])}")
    extra_names = after[len(TAIL):]
    if bad := [p for p in extra_names if not EXTRA.fullmatch(p)]:
        raise ConventionError(f"{path}: unknown trailing properties {', '.join(bad)}; this converter reads a "
                              f"Gaussian Wrapping / 3DGS point cloud, and refuses to guess at new fields")
    data = np.fromfile(path, dtype=np.float32, count=count * len(props), offset=offset)
    if data.size != count * len(props):
        raise ConventionError(f"{path}: truncated: {data.size} floats for {count} x {len(props)}")
    data = data.reshape(count, len(props))
    col = {p: i for i, p in enumerate(props)}
    take = lambda names: np.ascontiguousarray(data[:, [col[n] for n in names]])  # noqa: E731
    geom = {"x,y,z": ("x", "y", "z"), "scale_*": ("scale_0", "scale_1", "scale_2"),
            "rot_*": ("rot_0", "rot_1", "rot_2", "rot_3"), "f_dc_*": ("f_dc_0", "f_dc_1", "f_dc_2")}
    for label, names in geom.items():  # only `opacity` has a finite stand-in (`sanitise_opacity`)
        v = take(names)
        if not np.isfinite(v).all():
            raise ConventionError(f"{path}: {int((~np.isfinite(v)).sum())} non-finite values in {label}; the "
                                  f"GW fit did not converge and no finite value stands in for them")
    return GwFrame0(
        path=str(path), sha256=sha256(path), num_gaussians=count,
        xyz=take(("x", "y", "z")), f_dc=take(("f_dc_0", "f_dc_1", "f_dc_2")),
        opacity=take(("opacity",)), scale=take(("scale_0", "scale_1", "scale_2")),
        rot=take(("rot_0", "rot_1", "rot_2", "rot_3")), sh_rest=len(rest),
        extras={n: np.ascontiguousarray(data[:, col[n]]) for n in extra_names},
        properties=tuple(props))


def frame0_ply(root, scene: str, frame: int = 0, iteration: int = 30000) -> Path:
    """The GW point cloud of frame `frame` of `scene` under `root` (`--gw0-root`; a relative root is under the
    data root, `recipe.data_path`)."""
    from dynamic_shells.plugin.recipe import data_path

    return data_path(root) / FRAME0_PLY.format(scene=scene, frame=frame, iteration=iteration)


def read_init_cloud(path):
    """The dataset's `init_pt_cld.npz`: (M, 7) `x y z r g b seg`, seg exactly 0 or 1 (their `initialize_params`)."""
    path = Path(path)
    if not path.is_file():
        raise ConventionError(f"{path}: no init_pt_cld.npz; the segmentation labels come from the dataset's own "
                              f"frame-0 cloud")
    with np.load(path) as z:
        if "data" not in z:
            raise ConventionError(f"{path}: no `data` array (their `np.load(...)['data']`)")
        cloud = np.asarray(z["data"], dtype=np.float64)
    if cloud.ndim != 2 or cloud.shape[1] != 7:
        raise ConventionError(f"{path}: expected (M, 7) `x y z r g b seg`, got {cloud.shape}")
    seg = cloud[:, 6]
    if not np.isin(seg, (0.0, 1.0)).all():
        raise ConventionError(f"{path}: column 6 must be exactly 0 or 1; found {np.unique(seg)[:6]}")
    return cloud


# -- segmentation ---------------------------------------------------------------------------------------------


def segment(xyz, cloud, k: int = 8, max_dist: float = 0.05):
    """Per-Gaussian foreground labels, voted by the `k` nearest points of the dataset's labelled frame-0 cloud.

    -> `(seg (N,) float32 in {0, 1}, stats)`. A tie votes background, their conservative side: a background
    Gaussian that moves is a visible error, a foreground one that does not is not. `stats['far']` counts the
    Gaussians whose nearest labelled point is farther than `max_dist` metres; they keep that point's label and are
    reported, never dropped.
    """
    from scipy.spatial import cKDTree

    if k < 1:
        raise ValueError(f"k {k}: at least 1")
    pts, lab = cloud[:, :3], cloud[:, 6]
    k = min(k, len(pts))
    dist, idx = cKDTree(pts).query(np.asarray(xyz, dtype=np.float64), k=k)
    if k == 1:
        dist, idx = dist[:, None], idx[:, None]
    votes = lab[idx].sum(1)
    seg = (votes > k / 2).astype(np.float32)  # a tie -> background
    nearest = dist[:, 0]
    far = nearest > max_dist
    return seg, {"knn": int(k), "max_dist_m": float(max_dist), "far": int(far.sum()),
                 "far_frac": float(far.mean()), "nearest_p50_m": float(np.median(nearest)),
                 "nearest_p99_m": float(np.percentile(nearest, 99)), "nearest_max_m": float(nearest.max()),
                 "fg": int(seg.sum()), "bg": int(len(seg) - seg.sum()), "fg_frac": float(seg.mean()),
                 "cloud_fg_frac": float((lab > 0.5).mean()), "cloud_points": int(len(pts))}


# -- the D3DGS state ------------------------------------------------------------------------------------------


def scene_radius(md) -> float:
    """Their scene radius, from frame 0's camera centres (`train.py:initialize_params`), exactly."""
    cam_centers = np.linalg.inv(md["w2c"][0])[:, :3, 3]
    return float(1.1 * np.max(np.linalg.norm(cam_centers - np.mean(cam_centers, 0)[None], axis=-1)))


def sanitise_opacity(opacity, clamp: float = OPACITY_CLAMP):
    """GW's saturated opacities, finite. A Gaussian that trains to full opacity leaves `inverse_sigmoid` at
    `+inf`, which the PLY stores verbatim. Adam would turn those into NaN, and they would reach `params.npz`.

    `+-inf` becomes `+-clamp`, which at float32 is the same gaussian — `sigmoid(30)` is exactly 1.0 there, as
    `sigmoid(inf)` is, `sigmoid(-30)` is 9e-14, and GW's own finite logits reach only about 19, so nothing
    else moves. NaN is not clamped: it means something upstream is broken, and it raises. `clamp = 0` turns
    this off, and a non-finite opacity then fails validation.
    """
    o = np.asarray(opacity, np.float64).reshape(-1)
    if np.isnan(o).any():
        raise ConventionError(f"{int(np.isnan(o).sum())} opacities are NaN: the GW fit did not converge, and "
                              f"no finite value stands in for a NaN")
    stats = {"clamp": float(clamp), "posinf": int(np.isposinf(o).sum()), "neginf": int(np.isneginf(o).sum()),
             "finite_min": float(o[np.isfinite(o)].min(initial=0.0)),
             "finite_max": float(o[np.isfinite(o)].max(initial=0.0))}
    if clamp <= 0:
        return o, {**stats, "clamped": 0}
    stats["clamped"] = int((~np.isfinite(o)).sum() + (np.isfinite(o) & (np.abs(o) > clamp)).sum())
    return np.clip(np.nan_to_num(o, posinf=clamp, neginf=-clamp), -clamp, clamp), stats


def to_params(gw: GwFrame0, seg, clamp_colors: bool = True, opacity_clamp: float = OPACITY_CLAMP):
    """Their `params` dict as numpy float32, in their key order; `seg` (N,) in {0, 1} names the foreground.
    -> `(params, the opacity statistics)`."""
    seg = np.asarray(seg, dtype=np.float32).reshape(-1)
    if len(seg) != gw.num_gaussians:
        raise ConventionError(f"{len(seg)} labels for {gw.num_gaussians} gaussians")
    rgb = SH_C0 * gw.f_dc + 0.5
    if clamp_colors:
        rgb = np.clip(rgb, 0.0, 1.0)
    opacity, stats = sanitise_opacity(gw.opacity, opacity_clamp)
    return {
        "means3D": gw.xyz.astype(np.float32),
        "rgb_colors": rgb.astype(np.float32),
        "seg_colors": np.stack((seg, np.zeros_like(seg), 1 - seg), -1).astype(np.float32),
        "unnorm_rotations": gw.rot.astype(np.float32),
        "logit_opacities": opacity.astype(np.float32).reshape(-1, 1),
        "log_scales": gw.scale.astype(np.float32),
        "cam_m": np.zeros((MAX_CAMS, 3), np.float32),
        "cam_c": np.zeros((MAX_CAMS, 3), np.float32),
    }, stats


def to_variables(params: dict, md) -> dict:
    """Their `variables` dict at frame 0 (`train.py:initialize_params`), as numpy."""
    n = params["means3D"].shape[0]
    return {"max_2D_radius": np.zeros(n, np.float32), "scene_radius": scene_radius(md),
            "means2D_gradient_accum": np.zeros(n, np.float32), "denom": np.zeros(n, np.float32)}


# -- validation -----------------------------------------------------------------------------------------------


def mip_filter(xyz, w2cs, Ks, img_wh=None):
    """(N,) world size of one pixel at the nearest camera that sees each point: `rendering/mip.py:compute` in
    numpy, which is itself GW's `compute_3D_filter`. Used to check the world frame and camera conventions
    against the `filter_3D` the GW cloud carries.

    `w2cs` (C, 4, 4) and `Ks` (C, 3, 3) are one frame's rig; `img_wh` sizes the frustum slack, as there.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    w2cs, Ks = np.asarray(w2cs, dtype=np.float64), np.asarray(Ks, dtype=np.float64)
    dist = np.full(len(xyz), np.inf)
    seen = np.zeros(len(xyz), bool)
    focal = float(Ks[:, 0, 0].max())
    for w2c, K in zip(w2cs, Ks):
        cam = xyz @ w2c[:3, :3].T + w2c[:3, 3]
        z = cam[:, 2]
        zc = np.clip(z, 1e-3, None)
        W, H = (img_wh if img_wh is not None else (2.0 * K[0, 2], 2.0 * K[1, 2]))
        x = cam[:, 0] / zc * K[0, 0] + K[0, 2]
        y = cam[:, 1] / zc * K[1, 1] + K[1, 2]
        on = ((z > MIN_DEPTH) & (x >= -SCREEN_SLACK * W) & (x <= (1 + SCREEN_SLACK) * W)
              & (y >= -SCREEN_SLACK * H) & (y <= (1 + SCREEN_SLACK) * H))
        dist = np.where(on, np.minimum(dist, zc), dist)
        seen |= on
    if not seen.any():
        return np.zeros(len(xyz))
    dist[~seen] = dist[seen].max()
    return dist / max(focal, 1e-8) * PIXEL_TO_SIGMA


def check_layout(params: dict, variables: dict) -> dict:
    """Their layout exactly: the keys, shapes, dtypes and the ranges every downstream read assumes."""
    n = params["means3D"].shape[0]
    want = {"means3D": (n, 3), "rgb_colors": (n, 3), "seg_colors": (n, 3), "unnorm_rotations": (n, 4),
            "logit_opacities": (n, 1), "log_scales": (n, 3), "cam_m": (MAX_CAMS, 3), "cam_c": (MAX_CAMS, 3)}
    if list(params) != list(want):
        raise ConventionError(f"params keys {list(params)} are not their {list(want)} in their order")
    for k, shape in want.items():
        if params[k].shape != shape:
            raise ConventionError(f"params[{k!r}] has shape {params[k].shape}, not {shape}")
        if params[k].dtype != np.float32:
            raise ConventionError(f"params[{k!r}] is {params[k].dtype}, not float32")
        if not np.isfinite(params[k]).all():
            raise ConventionError(f"params[{k!r}] holds non-finite values")
    if set(variables) != {"max_2D_radius", "scene_radius", "means2D_gradient_accum", "denom"}:
        raise ConventionError(f"variables keys {sorted(variables)} are not their four")
    seg = params["seg_colors"]
    if not np.isin(seg[:, 0], (0.0, 1.0)).all() or not np.allclose(seg[:, 1], 0) \
            or not np.allclose(seg[:, 0] + seg[:, 2], 1):
        raise ConventionError("seg_colors must be (seg, 0, 1 - seg) with seg in {0, 1}, their own layout")
    fg = int((seg[:, 0] > 0.5).sum())
    if fg == 0 or fg == n:
        raise ConventionError(f"every gaussian is {'foreground' if fg else 'background'}: the fg/bg split drives "
                              f"every D3DGS term, and the refine's fg-first storage would be degenerate")
    norms = np.linalg.norm(params["unnorm_rotations"], axis=1)
    if float(norms.min()) < 1e-6:
        raise ConventionError(f"{int((norms < 1e-6).sum())} rotations have (near) zero norm: `F.normalize` would "
                              f"make them NaN")
    return {"num_gaussians": n, "num_fg": fg, "num_bg": n - fg, "fg_frac": fg / n,
            "quat_norm_p50": float(np.median(norms)), "quat_norm_min": float(norms.min()),
            "scale_m_p50": float(np.median(np.exp(params["log_scales"]).max(1))),
            "scale_m_p99": float(np.percentile(np.exp(params["log_scales"]).max(1), 99)),
            "opacity_p50": float(np.median(1 / (1 + np.exp(-params["logit_opacities"][:, 0])))),
            "rgb_min": float(params["rgb_colors"].min()), "rgb_max": float(params["rgb_colors"].max()),
            "scene_radius": float(variables["scene_radius"])}


def check_world(params: dict, cloud, md, gw: GwFrame0 | None = None, mip_tol: float = 0.05) -> dict:
    """The Panoptic conventions: the cloud sits where the dataset's own does, and — when the GW cloud carries
    `filter_3D` — the mip filter recomputed from the converted means and frame 0's rig reproduces it.

    `mip_tol` is the largest median relative difference allowed; a world frame, unit or camera convention that
    disagreed would be orders of magnitude out, never 5 %.
    """
    xyz = params["means3D"]
    lo, hi = np.asarray(cloud[:, :3].min(0)), np.asarray(cloud[:, :3].max(0))
    span = np.maximum(hi - lo, 1e-6)
    out = {"bbox_gw": [xyz.min(0).tolist(), xyz.max(0).tolist()],
           "bbox_init_cloud": [lo.tolist(), hi.tolist()],
           "inside_init_bbox_frac": float(((xyz >= lo - 0.5 * span) & (xyz <= hi + 0.5 * span)).all(1).mean())}
    if out["inside_init_bbox_frac"] < 0.5:
        raise ConventionError(f"only {out['inside_init_bbox_frac']:.1%} of the GW gaussians fall within the "
                              f"dataset frame-0 cloud's bounding box grown by half: the two are not in the same "
                              f"world frame or the same units ({out['bbox_gw']} vs {out['bbox_init_cloud']})")
    w2cs = np.asarray(md["w2c"][0], dtype=np.float64)
    Ks = np.asarray(md["k"][0], dtype=np.float64)
    out["cameras"] = int(len(w2cs))
    if gw is not None and "filter_3D" in gw.extras:
        theirs = np.asarray(gw.extras["filter_3D"], dtype=np.float64)
        ours = mip_filter(xyz, w2cs, Ks, (float(md["w"]), float(md["h"])))
        rel = np.abs(ours - theirs) / np.maximum(theirs, 1e-12)
        out["mip"] = {"median_rel_err": float(np.median(rel)), "p90_rel_err": float(np.percentile(rel, 90)),
                      "theirs_p50_mm": float(np.median(theirs) * 1000), "ours_p50_mm": float(np.median(ours) * 1000),
                      "tol": float(mip_tol)}
        if out["mip"]["median_rel_err"] > mip_tol:
            raise ConventionError(
                f"the mip filter recomputed from the converted means and frame 0's rig differs from the GW "
                f"cloud's own filter_3D by a median {out['mip']['median_rel_err']:.1%} (> {mip_tol:.0%}): the "
                f"world frame, the units or the camera convention do not match "
                f"(theirs {out['mip']['theirs_p50_mm']:.2f} mm, ours {out['mip']['ours_p50_mm']:.2f} mm)")
    return out


def validate(params: dict, variables: dict, cloud, md, gw: GwFrame0 | None = None, mip_tol: float = 0.05) -> dict:
    """Every check, as one record for `gw0.json`. Raises `ConventionError` on the first failure."""
    return {"layout": check_layout(params, variables), "world": check_world(params, cloud, md, gw, mip_tol)}


# -- provenance -----------------------------------------------------------------------------------------------


def provenance(gw: GwFrame0, cloud_path, seg_stats: dict, opacity_stats: dict, checks: dict,
               options: dict) -> dict:
    """The record written to `RUN/gw0.json`: where frame 0 came from, byte for byte, and what was decided."""
    return {
        "format": "d3dgs-gw0/1",
        "source": {"ply": gw.path, "sha256": gw.sha256, "num_gaussians": gw.num_gaussians,
                   "properties": list(gw.properties), "sh_rest_dropped": gw.sh_rest,
                   "extras_dropped": sorted(gw.extras)},
        "segmentation": {"init_pt_cld": str(cloud_path), "sha256": sha256(cloud_path), **seg_stats},
        "opacity": opacity_stats,
        "mapping": {"means3D": "x,y,z", "log_scales": "scale_0..2 (both exp)",
                    "logit_opacities": "opacity (both sigmoid), saturated rows clamped (see `opacity`)",
                    "unnorm_rotations": "rot_0..3 (both wxyz, normalised at use)",
                    "rgb_colors": f"{SH_C0} * f_dc + 0.5 (band 0)",
                    "seg_colors": "knn vote from the dataset's init_pt_cld",
                    "cam_m/cam_c": "zeros: GW's exposure lives in its training checkpoints (chkpnt*.pth), not in the exported cloud"},
        "options": options,
        "checks": checks,
    }


def write_provenance(run, record: dict) -> Path:
    path = Path(run) / "gw0.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1, sort_keys=False) + "\n")
    return path


# -- the tracker's entry point --------------------------------------------------------------------------------


@dataclass
class Plan:
    """What `--gw0-*` resolved to, before anything of theirs runs. The fixed choices: their per-camera exposure
    (`cam_m`/`cam_c`, GW's are not in the PLY) fitted at their lr; labels voted by the 8 nearest points of the
    dataset's init_pt_cld, a gaussian farther than 5 cm keeping its nearest label (reported); band-0 SH to RGB
    clipped into [0, 1]; GW's saturated opacities to +-`OPACITY_CLAMP` logits; the mip convention check at 0.05."""

    ply: Path
    init_cloud: Path
    adapt_iters: int
    train_appearance: bool

    def options(self) -> dict:
        return {"ply": str(self.ply), "init_cloud": str(self.init_cloud), "adapt_iters": self.adapt_iters,
                "fit_exposure": True, "train_appearance": self.train_appearance, "exposure_lr": 0.0, "seg_knn": 8,
                "seg_max_dist": 0.05, "clamp_colors": True, "mip_tol": 0.05, "opacity_clamp": OPACITY_CLAMP}


def plan(cfg, data) -> Plan | None:
    """-> the `Plan` when `--gw0-root` is set, else None (the run is an ordinary tracker run)."""
    if not cfg.gw0_root:
        return None
    ply = frame0_ply(cfg.gw0_root, data.seq, 0, cfg.gw0_iteration)
    if cfg.gw0_adapt_iters <= cfg.normal_warmup:
        raise ValueError(f"--gw0-adapt-iters {cfg.gw0_adapt_iters} is not past --normal-warmup "
                         f"{cfg.normal_warmup}: frame 0 would leave the mesh no iteration at all")
    return Plan(ply=ply.absolute(), init_cloud=(Path(data.root) / data.seq / "init_pt_cld.npz").absolute(),
                adapt_iters=cfg.gw0_adapt_iters, train_appearance=cfg.gw0_train_appearance)


def ensure(p: Plan, scene: str, scene_dir) -> None:
    """Make the scene's frame 0 when `p.ply` is missing: `scripts/frame0.py` (the paper's recipe), in this
    environment, into the `--gw0-root` the plan names (about 45 min on an A100; it resumes if interrupted)."""
    if p.ply.is_file():
        return
    root = p.ply.parents[4]  # ROOT/<scene>/frame_0000/point_cloud/iteration_N/point_cloud.ply
    print(f"gw0: no frame 0 for {scene} ({p.ply}): making it, about 45 min on an A100", flush=True)
    cmd = [sys.executable, "-m", "scripts.frame0", "--scene", scene, "--out", str(root), "--data-dir", str(scene_dir)]
    if subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1]).returncode != 0 or not p.ply.is_file():
        raise ConventionError(f"{p.ply}: no frame 0, and making it failed: see "
                              f"{root / scene / 'frame_0000' / 'logs' / 'train.log'}")

def build(p: Plan, md) -> tuple[dict, dict, dict]:
    """-> `(params, variables, the provenance record)` as numpy: the whole conversion, with no torch and no GPU,
    so a dry run exercises exactly what a training run does."""
    gw = read_ply(p.ply)
    cloud = read_init_cloud(p.init_cloud)
    seg, stats = segment(gw.xyz, cloud)
    params, opacity = to_params(gw, seg)
    variables = to_variables(params, md)
    checks = validate(params, variables, cloud, md, gw)
    return params, variables, provenance(gw, p.init_cloud, stats, opacity, checks, p.options())


def initialize_params(p: Plan, md, device="cuda") -> tuple[dict, dict, dict]:
    """`build`, then their dicts of `torch.nn.Parameter`s exactly as `train.py:initialize_params` returns them."""
    import torch

    params, variables, record = build(p, md)
    params = {k: torch.nn.Parameter(torch.tensor(v).to(device).float().contiguous().requires_grad_(True))
              for k, v in params.items()}
    variables = {k: (float(v) if k == "scene_radius" else torch.tensor(v).to(device).float())
                 for k, v in variables.items()}
    return params, variables, record


#: Everything the GW cloud supplies, which frame-0 adaptation must not move.
SUPPLIED = ("means3D", "rgb_colors", "seg_colors", "unnorm_rotations", "logit_opacities", "log_scales")


def freeze_supplied(optimizer, train_appearance: bool = False) -> dict:
    """Frame-0 adaptation: GW's geometry is the answer, so its means, rotations and scales stay fixed. By
    default all supplied state stays fixed; `train_appearance` releases only RGB DC and opacity at D3DGS's
    normal learning rates. Our normals/occupancy and their camera exposure still train, at their lrs. -> group
    lrs."""
    fixed = set(SUPPLIED) - ({"rgb_colors", "logit_opacities"} if train_appearance else set())
    out = {}
    for g in optimizer.param_groups:
        if g["name"] in fixed:
            g["lr"] = 0.0
        out[g["name"]] = float(g["lr"])
    return out


def restore_tracking_lrs(optimizer, stock_lrs: dict[str, float], freeze_colours: bool) -> dict[str, float]:
    """Undo only GW frame 0's adaptation freeze before tracking a later frame.

    `initialize_per_timestep` replaces means/rotation Parameters and Adam moments, but deliberately preserves each
    parameter group's lr, so without this the zero lrs set by `freeze_supplied` would hold for every later frame.
    D3DGS's normal post-frame-0 freeze of scales, opacities and cameras stays intact; colours resume only when the
    tracker was not asked to freeze them. Also called after a resume, since a frame-0 checkpoint stores the zero
    lrs.
    """
    tracked = {"means3D", "unnorm_rotations"}
    if not freeze_colours:
        tracked.add("rgb_colors")
    out = {}
    for g in optimizer.param_groups:
        name = g["name"]
        if name in tracked:
            if name not in stock_lrs:
                raise ConventionError(f"no stock learning rate for {name}")
            g["lr"] = stock_lrs[name]
        out[name] = float(g["lr"])
    return out


def tracking_stats(frames: list[dict], atol: float = 1e-7) -> dict:
    """Measure GW foreground motion and fail closed when the last frame is still frame 0."""
    if len(frames) < 2:
        raise ConventionError("GW tracking guard needs at least two frames")
    first, last = frames[0], frames[-1]
    fg = np.asarray(first["seg_colors"])[:, 0] > 0.5
    if not fg.any():
        raise ConventionError("GW tracking guard found no foreground Gaussians")
    delta = np.linalg.norm(np.asarray(last["means3D"])[fg] - np.asarray(first["means3D"])[fg], axis=1)
    if not np.isfinite(delta).all():
        raise ConventionError("GW tracking guard found non-finite foreground displacement")
    out = {"frames": len(frames), "foreground": int(fg.sum()), "mean_m": float(delta.mean()),
           "median_m": float(np.median(delta)), "p90_m": float(np.quantile(delta, 0.9)),
           "max_m": float(delta.max()), "atol_m": float(atol)}
    if out["median_m"] <= atol:
        raise ConventionError(f"GW tracker did not move foreground geometry after frame 0: {out}")
    return out


def write_tracking_guard(run, frames: list[dict]) -> dict:
    """Run the end-of-tracker motion guard and leave its measured evidence beside `gw0.json`."""
    stats = tracking_stats(frames)
    path = Path(run) / "gw0_tracking.json"
    path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    return stats


def summary(record: dict) -> str:
    """One log line a job's reader can check at a glance."""
    s, g, w = record["segmentation"], record["checks"]["layout"], record["checks"]["world"]
    mip, o = w.get("mip"), record["opacity"]
    return (f"gw0: {g['num_gaussians']} gaussians ({g['num_fg']} fg, {100 * g['fg_frac']:.1f}%) from "
            f"{record['source']['ply']} (sha {record['source']['sha256'][:12]}); seg knn {s['knn']} over "
            f"{s['cloud_points']} labelled points, {s['far']} farther than {s['max_dist_m']} m; "
            f"{o['clamped']} saturated opacities clamped to +-{o['clamp']:g}; "
            + (f"mip filter matches filter_3D to {100 * mip['median_rel_err']:.2f}% median"
               if mip else "no filter_3D in the cloud: the mip check was skipped")
            + f"; scene radius {g['scene_radius']:.4f}")


def frames_fingerprint(params: dict) -> str:
    """A short digest of the converted state, for the dry run."""
    h = hashlib.sha256()
    for k in sorted(params):
        v = np.ascontiguousarray(params[k], dtype=np.float32)
        h.update(k.encode())
        h.update(str(v.shape).encode())
        h.update(v.tobytes())
    return h.hexdigest()[:16]
