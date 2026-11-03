# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Adapted from Gaussian Wrapping (utils/tetmesh.py) and MILo (utils/delaunay_backend.py).
"""Delaunay tetrahedralization and marching tetrahedra over it.

Marching tetrahedra is adapted from NVIDIA kaolin
(kaolin/ops/conversions/tetmesh.py). Copyright (c) 2021,22 NVIDIA CORPORATION &
AFFILIATES. All rights reserved. Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

__all__ = ["BASE_TET_EDGES", "FLAT", "MarchedSurface", "marching_tetrahedra", "mean_sq_edge", "orient",
           "signed_quality", "signed_volumes", "triangulate", "unique_tet_edges"]

_TRIANGLE_TABLE = torch.tensor([
    [-1, -1, -1, -1, -1, -1], [1, 0, 2, -1, -1, -1], [4, 0, 3, -1, -1, -1], [1, 4, 2, 1, 3, 4],
    [3, 1, 5, -1, -1, -1], [2, 3, 0, 2, 5, 3], [1, 4, 0, 1, 5, 4], [4, 2, 5, -1, -1, -1],
    [4, 5, 2, -1, -1, -1], [4, 1, 0, 4, 5, 1], [3, 2, 0, 3, 5, 2], [1, 3, 5, -1, -1, -1],
    [4, 1, 2, 4, 3, 1], [3, 0, 4, -1, -1, -1], [2, 0, 1, -1, -1, -1], [-1, -1, -1, -1, -1, -1],
], dtype=torch.long)
_NUM_TRIANGLES = torch.tensor([0, 1, 1, 2, 1, 2, 2, 1, 1, 2, 2, 1, 2, 1, 1, 0], dtype=torch.long)
#: The six edges of a tetrahedron as flat pairs of local corner indices, in the
#: slot order `_TRIANGLE_TABLE` is written against, which `unique_tet_edges`' inverse keeps.
BASE_TET_EDGES = torch.tensor([0, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3], dtype=torch.long)
_V_ID = torch.pow(2, torch.arange(4, dtype=torch.long))


def unique_tet_edges(tets: Tensor, n: int, return_inverse: bool = False):
    """(E, 2) long unique edges of the (T, 4) `tets` over `n` vertices, ascending, with
    `edge[:, 0] < edge[:, 1]`; `return_inverse` adds each of the (6T,) tet edges' row."""
    ends = tets[:, BASE_TET_EDGES.to(tets.device)].reshape(-1, 2)
    key = ends.min(1).values.long() * n + ends.max(1).values.long()
    del ends
    if return_inverse:
        key, inverse = torch.unique(key, return_inverse=True)
        return torch.stack([key // n, key % n], 1), inverse
    key = torch.unique(key)
    return torch.stack([key // n, key % n], 1)


@dataclass
class MarchedSurface:
    """A surface as a rule for building vertices from any posing of the pivots."""

    edge: Tensor  # (V, 2) long, pivot indices, edge[:, 0] < edge[:, 1]
    weight: Tensor  # (V,) in [0, 1]; verts = p[edge0] * (1 - w) + p[edge1] * w
    faces: Tensor  # (F, 3) long, indices into the vertex array

    @property
    def num_verts(self) -> int:
        return self.edge.shape[0]

    @property
    def num_faces(self) -> int:
        return self.faces.shape[0]

    def positions(self, pivots: Tensor) -> Tensor:
        a, b = pivots[self.edge[:, 0]], pivots[self.edge[:, 1]]
        w = self.weight[:, None]
        return a * (1.0 - w) + b * w

    def interpolate(self, values: Tensor) -> Tensor:
        a, b = values[self.edge[:, 0]], values[self.edge[:, 1]]
        w = self.weight.reshape(-1, *([1] * (values.dim() - 1)))
        return a * (1.0 - w) + b * w


def marching_tetrahedra(
    tets: Tensor, sdf: Tensor, *, num_verts: int | None = None
) -> MarchedSurface:
    """Surface of `sdf = 0` through the (T, 4) tetrahedra; `sdf` is (P,), positive outside.

    Differentiable in `sdf` through `weight` only: which edges cross and how the
    faces are wired depend on `sign(sdf)`, so gradient can slide a vertex along
    its edge but cannot create or destroy a face (upstream's split too).
    `num_verts` is the pivot count the tets index; a stale `sdf` from another
    pivot set would otherwise index silently.
    """
    assert num_verts is None or sdf.shape[0] == num_verts, (
        f"sdf has {sdf.shape[0]} values for {num_verts} tet vertices")
    device = tets.device
    with torch.no_grad():
        occ = sdf > 0
        occ_fx4 = occ[tets.reshape(-1)].reshape(-1, 4)
        occ_sum = occ_fx4.sum(-1)
        valid = (occ_sum > 0) & (occ_sum < 4)

        unique_edges, idx_map = unique_tet_edges(tets[valid], sdf.shape[0], return_inverse=True)

        crossing = occ[unique_edges.reshape(-1)].reshape(-1, 2).sum(-1) == 1
        mapping = torch.full((unique_edges.shape[0],), -1, dtype=torch.long, device=device)
        mapping[crossing] = torch.arange(int(crossing.sum()), dtype=torch.long, device=device)
        idx_map = mapping[idx_map].reshape(-1, 6)

        edge = unique_edges[crossing]

        tet_index = (occ_fx4[valid] * _V_ID.to(device)).sum(-1)
        num_tri = _NUM_TRIANGLES.to(device)[tet_index]
        table = _TRIANGLE_TABLE.to(device)
        one, two = num_tri == 1, num_tri == 2
        faces = torch.cat([
            torch.gather(idx_map[one], 1, table[tet_index[one]][:, :3]).reshape(-1, 3),
            torch.gather(idx_map[two], 1, table[tet_index[two]][:, :6]).reshape(-1, 3),
        ], dim=0)

    end_sdf = sdf[edge.reshape(-1)].reshape(-1, 2).abs()
    # Upstream's `verts = p0 * n1 + p1 * n0` (extraction/mesh.py:178-179) with
    # n = |sdf| / sum|sdf|, i.e. w = n0: the vertex sits near the end closer to 0.
    weight = end_sdf[:, 0] / end_sdf.sum(dim=1).clamp_min(1e-12)
    return MarchedSurface(edge=edge, weight=weight, faces=faces)


_TETRANERF = []  # [cpp] once its import succeeded, [None] once it failed


def _tetranerf(method: str):
    """tetranerf's extension for `method` ("auto" or "tetranerf"), else None; the import is tried once."""
    if method == "scipy":
        return None
    if not _TETRANERF:
        try:
            from tetranerf.utils.extension import cpp
        except ImportError:
            cpp = None
        _TETRANERF.append(cpp)
    if _TETRANERF[0] is None and method == "tetranerf":
        from tetranerf.utils.extension import cpp  # noqa: F401  (raises the ImportError)
    return _TETRANERF[0]


def _qhull(pts: np.ndarray, joggle: bool) -> np.ndarray:
    from scipy.spatial import Delaunay, QhullError

    try:
        return Delaunay(pts).simplices
    except QhullError:  # qhull's wide merge on nearly degenerate sites (QH6271): joggle instead
        if not joggle:
            raise
        # No Qz: with QJ, scipy keeps its point at infinity (index P) in the simplices.
        return Delaunay(pts, qhull_options="Qbb Qc Q12 QJ").simplices


def qhull_many(arrays: list, joggle: bool = True) -> list:
    """Qhull's Delaunay simplices of each (P_i, 3) array, in parallel threads (Qhull runs without the GIL; each
    call is the one it would be alone). A QhullError (with `joggle=False`) is returned in its place."""
    from scipy.spatial import QhullError

    def one(a):
        try:
            return _qhull(a, joggle)
        except QhullError as e:
            return e

    n = min(len(arrays), len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)
    if n <= 1:
        return [one(a) for a in arrays]
    with ThreadPoolExecutor(n) as ex:
        return list(ex.map(one, arrays))


def _tets(points: Tensor, simplices: np.ndarray) -> Tensor:
    return orient(points, torch.from_numpy(np.ascontiguousarray(simplices)).to(points.device).long())


@torch.no_grad()
def triangulate(points: Tensor, method: str = "scipy", *, joggle: bool = True) -> Tensor:
    """(P, 3) -> (T, 4) long tetrahedra on the same device as `points`, each wound positive on
    `points` (`orient`). `joggle=False` lets scipy's QhullError propagate instead of retrying with
    joggled input. scipy (Qhull) is the default, the method's; "auto" is tetranerf if it is built, else scipy:
    tetranerf gives a different tetrahedralization."""
    if method not in ("auto", "tetranerf", "scipy"):
        raise ValueError(f"unknown Delaunay backend {method!r}")
    cpp = _tetranerf(method)
    if cpp is not None:
        return orient(points, cpp.triangulate(points.detach().cpu()).to(points.device).long())
    out = qhull_many([points.detach().cpu().numpy()], joggle)[0]
    if isinstance(out, Exception):
        raise out
    return _tets(points, out)


@torch.no_grad()
def triangulate_parts(points: Tensor, fg: Tensor, method: str = "scipy", bg: bool = True) -> Tensor:
    """(T, 4) long: one Delaunay over the `fg` points ((P,) bool) and one over the rest (`bg=False`: none),
    concatenated and indexed back into `points`, so no tetrahedron joins the two parts. A part of fewer than 4
    points has none, nor do qhull's tets on its point at infinity (kept under QJ); each tet is wound positive
    on `points`, as `triangulate`'s. With scipy the two run at once."""
    if method not in ("auto", "tetranerf", "scipy"):
        raise ValueError(f"unknown Delaunay backend {method!r}")
    out = [torch.zeros(0, 4, dtype=torch.long, device=points.device)]
    parts = [i for i in (torch.nonzero(p)[:, 0] for p in ((fg, ~fg) if bg else (fg,))) if i.numel() >= 4]
    if _tetranerf(method) is not None:
        tets = [triangulate(points[idx], method) for idx in parts]
    else:
        host = points.detach().cpu().numpy()
        simplices = qhull_many([host[idx.cpu().numpy()] for idx in parts])
        for s in simplices:
            if isinstance(s, Exception):
                raise s
        tets = [_tets(points[idx], s) for idx, s in zip(parts, simplices)]
    for idx, t in zip(parts, tets):
        out.append(idx[t[(t < idx.numel()).all(1)]])
    return torch.cat(out)


#: `--milo.split-fg-bg` and `--shared.pivot-graph.split-fg-bg`: off (one Delaunay, fg and bg joined), separate (one
#: per part, `triangulate_parts`), drop (the one Delaunay without what joins them: no new tet across a gap the other
#: part filled).
SPLITS = ("off", "separate", "drop")


@torch.no_grad()
def triangulate_split(points: Tensor, fg: Tensor, mode: str = "off", method: str = "scipy") -> Tensor:
    """(T, 4) long tets over `points` (`SPLITS`): `triangulate` ("off"), `triangulate_parts` over `fg` ((P,) bool)
    and the rest ("separate"), or `triangulate` without the tets with a corner in each part ("drop")."""
    if mode not in SPLITS:
        raise ValueError(f"split {mode!r}: one of {SPLITS}")
    if mode == "separate":
        return triangulate_parts(points, fg, method)
    tets = triangulate(points, method)
    if mode == "drop":
        pad = fg.new_zeros(1)  # qhull's point at infinity (index P, kept under QJ) is in neither part
        f, b = torch.cat([fg, pad])[tets], torch.cat([~fg, pad])[tets]
        tets = tets[~(f.any(1) & b.any(1))]
    return tets


@torch.no_grad()
def orient(points: Tensor, tets: Tensor) -> Tensor:
    """(T, 4) `tets` with corners 2 and 3 swapped wherever the signed volume over the (P, 3) `points`
    is negative, so every tet is wound positive on the points it was built from. Neither backend
    fixes a winding; with this one, a negative tet has turned over since this Delaunay. A tet on qhull's
    point at infinity (index P, kept under QJ) is left as it is."""
    real = (tets < points.shape[0]).all(dim=1)
    neg = torch.zeros_like(real)
    neg[real] = signed_volumes(points.detach(), tets[real]) < 0
    return torch.where(neg[:, None], tets[:, [0, 1, 3, 2]], tets)


def signed_volumes(points: Tensor, tets: Tensor) -> Tensor:
    """(T,) signed volume of each of the (T, 4) `tets` over the (P, 3) `points`, differentiable.
    `triangulate` winds each tet positive on the points it was built from, so a negative one has
    turned over since."""
    a = points[tets[:, 0]]
    b = points[tets[:, 1]] - a
    c = points[tets[:, 2]] - a
    d = points[tets[:, 3]] - a
    return (b * torch.linalg.cross(c, d, dim=-1)).sum(-1) / 6.0


#: A regular tet's volume over its edge length cubed: no tet has more for its RMS edge length.
REGULAR_TET = 1.0 / (6.0 * math.sqrt(2.0))
#: The `signed_quality` below which a tet counts as flat.
FLAT = 0.05


def mean_sq_edge(v: Tensor) -> Tensor:
    """(..., 4, 3) corners -> (...) the mean of the six squared edge lengths."""
    ends = BASE_TET_EDGES.to(v.device).reshape(6, 2)
    return (v[..., ends[:, 0], :] - v[..., ends[:, 1], :]).pow(2).sum(-1).mean(-1)


def signed_quality(v: Tensor) -> Tensor:
    """(..., 4, 3) corners -> (...): the signed volume over the regular tet's at the same RMS edge,
    1 regular, 0 flat, -1 regular and inside out; negative on a tet turned over since `triangulate`.
    The clamp only guards four coincident corners."""
    e = v[..., 1:, :] - v[..., :1, :]
    vol = (e[..., 0, :] * torch.linalg.cross(e[..., 1, :], e[..., 2, :], dim=-1)).sum(-1) / 6.0
    return vol / mean_sq_edge(v).clamp_min(1e-24).pow(1.5) / REGULAR_TET
