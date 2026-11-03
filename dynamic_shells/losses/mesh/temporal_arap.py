# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Mesh ARAP between neighbouring frames: the posed mesh at frame t against the same mesh (same marched
surface: same faces, same vertex rule) posed at t - 1 and t + 1, held fixed.

For each neighbour frame u, every mesh edge e = (i, j) is compared with its own vector at u after the best
rotation of each end (Sorkine & Alexa, "As-Rigid-As-Possible Surface Modeling", SGP 2007, uniform weights):

    E_u = sum_e (|e_t - R_i e_u|^2 + |e_t - R_j e_u|^2) / 2  /  sum_e |e_u|^2,

with R_i = argmin over rotations of sum_{e at i} |e_t - R e_u|^2 (the SVD of sum e_u e_t^T, reflection-free),
taken without gradient (the energy's gradient at the optimal rotations, by the envelope theorem). Zero for any
rigid motion of each vertex's neighbourhood (a spinning ball, a turning hand); a face that turns over or folds
between u and t has edges no rotation explains. Dimensionless: the non-rigid change as a share of the edge length,
squared. The term is the mean of E_u over the neighbours inside the sequence.
"""

from __future__ import annotations

import torch
from torch import Tensor

from dynamic_shells.losses.mesh.svd3 import svd3


def neighbour_frames(t: int, num_frames: int) -> list[int]:
    """The adjacent frames ``t - 1`` and ``t + 1`` that are in range."""
    return [t + d for d in (-1, 1) if 0 <= t + d < num_frames]


def face_edges(faces: Tensor, keep: Tensor | None = None) -> Tensor:
    """(E, 2) the unique undirected edges of (F, 3) `faces`, smaller index first; `keep` (V,) bool keeps only
    edges with both ends kept."""
    f = faces.long()
    e = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 0).sort(dim=1).values
    if keep is not None:
        e = e[keep[e[:, 0]] & keep[e[:, 1]]]
    if len(e) == 0:
        return e
    n = int(f.max()) + 1
    key = torch.unique(e[:, 0] * n + e[:, 1])
    return torch.stack([key // n, key % n], 1)


@torch.no_grad()
def best_rotations(edges: Tensor, cur: Tensor, ref: Tensor, num_verts: int) -> Tensor:
    """(V, 3, 3) per vertex the rotation R minimising sum over its edges |cur - R ref|^2; `cur`, `ref` (E, 3)
    edge vectors. A vertex on no edge gets the identity."""
    used, loc = torch.unique(edges, return_inverse=True)
    R = torch.eye(3, device=cur.device, dtype=cur.dtype).repeat(num_verts, 1, 1)
    R[used] = edge_rotations(loc, cur, ref, len(used))
    return R


@torch.no_grad()
def edge_rotations(edges: Tensor, cur: Tensor, ref: Tensor, num_verts: int) -> Tensor:
    """`best_rotations` for vertices `0 .. num_verts - 1`, each on an edge: the SVD runs on those alone."""
    S = cur.new_zeros(num_verts, 3, 3)
    outer = ref[:, :, None] * cur[:, None, :]                       # (E, 3, 3): ref cur^T, sign-free per end
    S.index_add_(0, edges[:, 0], outer)
    S.index_add_(0, edges[:, 1], outer)
    S = S + 1e-12 * torch.eye(3, device=S.device, dtype=S.dtype)
    U, _, Vh = svd3(S)  # the `svd3.cu` kernel: ~100x faster than torch.linalg.svd on the GPU
    V = Vh.transpose(1, 2)
    R = V @ U.transpose(1, 2)
    flip = torch.linalg.det(R) < 0
    if bool(flip.any()):
        V = V.clone()
        V[flip, :, 2] = -V[flip, :, 2]
        R = torch.where(flip[:, None, None], V @ U.transpose(1, 2), R)
    return R


def edge_vertices(edges: Tensor) -> tuple[Tensor, int]:
    """`(loc, n)`: `edges` (E, 2) renumbered over the `n` vertices on an edge, in vertex order."""
    used, loc = torch.unique(edges, return_inverse=True)
    return loc, len(used)


def arap_energy(verts: Tensor, ref_verts: Tensor, edges: Tensor,
                on_edges: tuple[Tensor, int] | None = None) -> tuple[Tensor, dict]:
    """`(E, stats)`: `verts` (V, 3) live at frame t, `ref_verts` (V, 3) the same vertices at a neighbour frame
    (detached here), `edges` (E, 2); `on_edges` is `edge_vertices(edges)` if given."""
    ref_verts = ref_verts.detach()
    if len(edges) == 0:
        return verts.sum() * 0.0, {}
    cur = verts[edges[:, 1]] - verts[edges[:, 0]]
    ref = ref_verts[edges[:, 1]] - ref_verts[edges[:, 0]]
    # The rotations of the vertices on an edge only (the edges may keep a small share of the mesh: `fg_only`)
    loc, n = on_edges if on_edges is not None else edge_vertices(edges)
    R = edge_rotations(loc, cur.detach(), ref, n)
    r_i = cur - torch.einsum("eab,eb->ea", R[loc[:, 0]], ref)
    r_j = cur - torch.einsum("eab,eb->ea", R[loc[:, 1]], ref)
    per_edge = 0.5 * (r_i.square().sum(-1) + r_j.square().sum(-1))
    norm = ref.square().sum(-1).sum().clamp_min(1e-20)
    energy = per_edge.sum() / norm
    with torch.no_grad():
        rel = per_edge / ref.square().sum(-1).clamp_min(1e-20)
        stats = {"edges": float(len(edges)), "rel_p50": rel.median(), "rel_p99": rel.quantile(0.99)
                 if len(rel) < 16_000_000 else rel.max()}
    return energy, stats
