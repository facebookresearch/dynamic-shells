# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# The visibility rule is a port of Kubric's (Copyright 2022 The Kubric Authors), licensed under the Apache
# License, Version 2.0.
"""The benchmark's queries and ground-truth 3D tracks of one converted MOVi-F scene (`docs/data/kubric.md`).

A query is an object pixel (segmentation != 0) on the stride-4 stored grid of any frame, at its true raster location
(j + 0.25, i + 0.25), unprojected with its z-depth and carried rigidly by its instance to every frame. Visibility is a
numpy port of Kubric's point-tracking rule (kubric challenges/point_tracking/dataset.py: single_object_reproject,
estimate_occlusion_by_depth_and_segment, rotate_surface_normals and the trust_sn test of track_points), with one
change: the 4 occlusion neighbours are the stored samples around the point, floor(raster - 0.25), where Kubric takes
floor(raster - 0.5) for samples at pixel centres.
"""
import time
from pathlib import Path

import numpy as np

from scripts.data._kubric_source import PIXEL_OFFSET, quat_to_rot

STRIDE = 4
MOVING = 0.05  # a GT position more than this from its query-frame position is moving (Kubric units)


def ray_depth(s):
    """Decoded MOVi-F depth layer: distance from the camera centre."""
    lo, hi = s["depth_range"].astype(np.float64)
    return s["depth_u16"] / 65535.0 * (hi - lo) + lo


def unproject(K, c2w, x, y, z):
    """Raster (x, y) with z-depth, per-point c2w (N, 4, 4) -> world (N, 3)."""
    p = np.stack([(x - K[0, 2]) / K[0, 0] * z, (y - K[1, 2]) / K[1, 1] * z, z], -1)
    return np.einsum("nij,nj->ni", c2w[:, :3, :3], p) + c2w[:, :3, 3]


def project(K, w2c, X):
    """World X (..., 3) with matching w2c (..., 4, 4) -> raster uv (..., 2) and z (...)."""
    c = np.einsum("...ij,...j->...i", w2c[..., :3, :3], X) + w2c[..., :3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = c[..., :2] / c[..., 2:] * K[[0, 1], [0, 1]] + K[:2, 2]
    return uv, c[..., 2]


def visibility(uv, z, xyz, nrm, t, i, j, seg, nmap, ray, cam, nb=PIXEL_OFFSET):
    """Kubric's single_object_reproject: in front, in frame, not occluded by depth/segment, not facing away.

    nb: stored sample (i, j) sits at raster (j + nb, i + nb), so the samples around raster uv are floor(uv - nb) and
    +1; nb = 0.5 is Kubric's floor(raster - 0.5), which assumes pixel-centre samples.
    """
    T, H, W = ray.shape
    # estimate_occlusion_by_depth_and_segment: the 4 stored samples around the point, max depth vs 0.99 x ray
    # distance, the query's segment value must appear among them.
    x, y = (np.floor(np.nan_to_num(uv[..., a] - nb)) for a in (0, 1))
    xs = [np.clip(x + d, 0, W - 1).astype(np.intp) for d in (0, 1)]
    ys = [np.clip(y + d, 0, H - 1).astype(np.intp) for d in (0, 1)]
    tt = np.arange(T)
    nb = [(tt, yy, xx) for yy in ys for xx in xs]
    occ = np.max([ray[n] for n in nb], 0) < 0.99 * np.linalg.norm(xyz - cam, axis=-1)
    occ |= ~np.any([seg[n] == seg[t, i, j][:, None] for n in nb], 0)
    occ |= ~((z > 0) & (uv[..., 0] >= 0) & (uv[..., 0] <= W) & (uv[..., 1] >= 0) & (uv[..., 1] <= H))
    # rotate_surface_normals: faces away if the carried query normal points away from the camera; ignored when the
    # query itself faces away, and only applied where the normal map is smooth (trust_sn: at most 2 of the 4 diagonal
    # neighbours, zero padded, differ by more than 0.05).
    away = np.sum(nrm * (xyz - cam), -1) > 0
    away &= ~away[np.arange(len(t)), t][:, None]
    pad = np.pad(nmap, ((0, 0), (1, 1), (1, 1), (0, 0)))
    n_diff = sum(np.sum((pad[t, i + a, j + b] - nmap[t, i, j]) ** 2, -1) > 0.05**2 for a in (0, 2) for b in (0, 2))
    away &= (n_diff <= 2)[:, None]
    return ~(occ | away)


def scene_gt(d, nb=PIXEL_OFFSET):
    """(queries, gt) arrays of the converted scene directory d (nb: see `visibility`)."""
    s = np.load(d / "scene.npz")
    cams = np.load(d / "cams.npz")
    K, c2w, w2c = cams["K"], cams["c2w"], cams["w2c"]
    seg = s["seg"]
    t, i, j = np.nonzero(seg[:, ::STRIDE, ::STRIDE])
    i, j = i * STRIDE, j * STRIDE
    k = seg[t, i, j].astype(np.intp) - 1
    x, y = j + PIXEL_OFFSET, i + PIXEL_OFFSET
    X = unproject(K, c2w[t], x, y, np.load(d / "depth_z.npy")[t, i, j].astype(np.float64))
    # X(t') = R_k(t') R_k(t)^T (X - p_k(t)) + p_k(t'); the query normal turns with the same rotation.
    R = quat_to_rot(s["inst_quaternions"].astype(np.float64))
    P = s["inst_positions"].astype(np.float64)
    Rrel = R[k] @ np.swapaxes(R[k, t], -1, -2)[:, None]
    xyz = (Rrel @ (X - P[k, t])[:, None, :, None])[..., 0] + P[k]
    nmap = s["normal_u16"] / 65535.0 * 2 - 1
    nrm = (Rrel @ nmap[t, i, j][:, None, :, None])[..., 0]
    uv, z = project(K, w2c, xyz)
    vis = visibility(uv, z, xyz, nrm, t, i, j, seg, nmap, ray_depth(s), c2w[:, :3, 3], nb)
    q = dict(query=np.stack([t, x, y], -1).astype(np.float32), pix=np.stack([i, j], -1).astype(np.int32),
             inst=k.astype(np.int16))
    # moving on the stored float32 positions, differenced in float64 like the evaluation's errors
    p = xyz.astype(np.float32).astype(np.float64)
    g = dict(xyz=xyz.astype(np.float32), uv=uv.astype(np.float32), vis=vis,
             moving=np.linalg.norm(p - p[np.arange(len(t)), t][:, None], axis=-1) > MOVING)
    return q, g


def write_gt(args) -> str:
    """V1/gt/<name>/{queries.npz, gt.npz} of (V1, name); returns a one-line summary."""
    v1, name = args
    t0 = time.time()
    q, g = scene_gt(Path(v1) / "scenes" / name)
    out = Path(v1) / "gt" / name
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "queries.npz", **q)
    np.savez(out / "gt.npz", **g)
    vq = g["vis"][np.arange(len(q["query"])), q["query"][:, 0].astype(int)]
    return (f"{name}: N={len(vq)} vis={g['vis'].mean():.3f} query_frame_occluded={(~vq).sum()} "
            f"moving={g['moving'].mean():.3f} {time.time() - t0:.1f}s")
