# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Taubin smoothing (Taubin 1995, "A signal processing approach to fair surface design") of a fixed-connectivity mesh
over a sequence.

Each step moves every vertex toward the mean of its edge neighbours (the umbrella Laplacian L = W - I of the mesh's
own edges): a shrinking step v += lam L v, then an inflating one v += mu L v with mu < -lam. The pair is a low-pass
filter with pass-band frequency k_PB = 1/lam + 1/mu (0.5 / -0.53: k_PB ~ 0.11, Taubin's choice), so high-frequency
noise (folds, speckle, facets) is removed while the shape keeps its size, unlike plain Laplacian smoothing.

The live mesh keeps one connectivity for the whole sequence, so the operator is built once from its faces and the same
linear map smooths every frame's posed vertices: the smoothed mesh keeps the faces, the correspondence and the clusters,
and adds no flicker (the smoothed vertices move only as the live ones do). Only the foreground moves: a vertex moves if
all its pivots are on foreground gaussians and it lies on a face of such vertices; the graph is those faces' edges.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor

__all__ = ["TaubinSpec", "TaubinSmoothing", "moving_part", "smooth_frames"]


@dataclass(frozen=True)
class TaubinSpec:
    iterations: int = 10  # (lam, mu) step pairs
    lam: float = 0.5
    mu: float = -0.53
    part: str = "fg"  # "fg": the foreground moves, the background stays; "all": every vertex on a face

    def as_dict(self) -> dict:
        return asdict(self)


class TaubinSmoothing:
    """The (lam, mu) umbrella-Laplacian smoothing of `faces` (F, 3) over `num_verts` vertices, built once; only the
    vertices in `moving` (V,) bool that lie on a face of `faces` move. Call it on any (V, 3) posing."""

    def __init__(self, faces: Tensor, num_verts: int, spec: TaubinSpec = TaubinSpec(), moving: Tensor | None = None):
        if spec.iterations < 0 or not spec.lam > 0 or not spec.mu < -spec.lam:
            raise ValueError(f"Taubin needs iterations >= 0, lam > 0 and mu < -lam, got {spec}")
        faces = faces.long()
        e = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        e = torch.cat([e, e.flip(1)])
        key = torch.unique(e[:, 0] * num_verts + e[:, 1])
        r, c = key // num_verts, key % num_verts
        deg = torch.zeros(num_verts, device=faces.device).index_add_(0, r, torch.ones(r.shape[0], device=faces.device))
        self.W = torch.sparse_coo_tensor(torch.stack([r, c]), 1.0 / deg[r], (num_verts, num_verts)).coalesce()
        self.move = deg > 0
        if moving is not None:
            self.move &= moving.to(self.move.device)
        self.spec = spec

    def __call__(self, verts: Tensor) -> Tensor:
        W = self.W if self.W.dtype == verts.dtype else self.W.to(verts.dtype)
        m = self.move[:, None].to(verts.dtype)
        v = verts
        for _ in range(self.spec.iterations):
            for f in (self.spec.lam, self.spec.mu):
                v = v + f * m * (torch.sparse.mm(W, v) - v)
        return v


def moving_part(pivot_gauss: Tensor, edge: Tensor, faces: Tensor, num_fg: int, part: str = "fg") -> tuple[Tensor, Tensor]:
    """-> (the faces the smoothing graph uses, (V,) bool vertices allowed to move) of a mesh binding's parts."""
    if part == "all":
        return faces, torch.ones(edge.shape[0], dtype=torch.bool, device=faces.device)
    if part != "fg":
        raise ValueError(f"part {part!r}: fg or all")
    fg = (pivot_gauss[edge] < num_fg).all(1)
    return faces[fg[faces].all(1)], fg


@torch.no_grad()
def smooth_frames(posed, num_frames: int, smoother: TaubinSmoothing, device=None) -> Tensor:
    """(T, V, 3) float32 on the CPU: `smoother` applied to `posed(t)` (the (V, 3) vertices at frame t) for every frame."""
    out = None
    for t in range(num_frames):
        v = smoother(posed(t).to(device) if device is not None else posed(t)).float().cpu()
        if out is None:
            out = torch.empty(num_frames, *v.shape, dtype=torch.float32)
        out[t] = v
    return out if out is not None else torch.empty(0, 0, 3)
