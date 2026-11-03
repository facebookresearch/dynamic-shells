# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The canonical pivot Delaunay as a neighbour graph, read by the rigid-edge term (`rigidity.rigid_edge`).

A pivot is `mean + R(q) @ offset`, so two gaussians can hold their centres still and
still have their pivots separate through a scale change; mesh vertices live on pivot
edges, so this is the graph that has to hold still.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from dynamic_shells.milo.pivots import build_pivots, pose_offsets
from dynamic_shells.milo.tets import SPLITS, triangulate, triangulate_parts, unique_tet_edges


@dataclass
class PivotGraph:
    """Unique Delaunay edges over the canonical pivots of the population it was built from."""

    edge: Tensor        # (E, 2) long, into the pivot array
    gauss: Tensor       # (P,) long, pivot -> gaussian
    #: (P, 3) in the gaussian's frame, detached: live, the cheapest way to shorten every
    #: edge is to shrink `scales` and collapse the pivots onto their centres.
    offset: Tensor
    num_gauss: int
    num_fg: int
    rest: Tensor        # (E,) canonical length
    #: (E,) `scale_i + scale_j`, detached: live, the cheapest cut is to grow the gaussians.
    budget: Tensor

    @classmethod
    @torch.no_grad()
    def build(cls, model, n_pivots: int = 2, std_factor: float = 3.0, split_fg_bg: str = "off") -> "PivotGraph":
        """No bg-bg edge (constant in time, as bg has no motion); the fg-bg ones anchor bg-coloured gaussians
        classified fg. `split_fg_bg` (`tets.SPLITS`): no edge joins fg and bg, from one Delaunay over the fg's
        pivots ("separate") or the one Delaunay without its fg-bg edges ("drop")."""
        if split_fg_bg not in SPLITS:
            raise ValueError(f"split_fg_bg {split_fg_bg!r}: one of {SPLITS}")
        pivots = build_pivots(model, n_pivots, std_factor)
        fg = pivots.gauss < pivots.num_fg
        if split_fg_bg == "separate":
            tets = triangulate_parts(pivots.points, fg, bg=False)
        else:
            tets = triangulate(pivots.points)
        e = unique_tet_edges(tets, pivots.num_pivots)
        if split_fg_bg == "drop":
            e = e[fg[e[:, 0]] == fg[e[:, 1]]]
        e = e[fg[e[:, 0]] | fg[e[:, 1]]]
        e0, e1 = e[:, 0], e[:, 1]
        return cls(e, pivots.gauss, pivots.offset.detach().clone(), int(model.num_gaussians),
                   int(pivots.num_fg), (pivots.points[e0] - pivots.points[e1]).norm(dim=-1),
                   (pivots.scale[e0] + pivots.scale[e1]).clamp_min(1e-12))

    def pose(self, means: Tensor, quats: Tensor) -> Tensor:
        """(P, 3) pivots at one timestep of all G gaussians, live in `means`/`quats`."""
        return pose_offsets(means[self.gauss], quats[self.gauss], self.offset)

    def reduce_views(self, per_view: list[Tensor]) -> Tensor:
        """(E,) residuals of several views -> `mean_e max_t` (each edge judged by its worst view of the batch); 0
        without edges."""
        stacked = torch.stack(per_view, dim=0)
        if stacked.numel() == 0:
            return stacked.sum()
        return stacked.max(dim=0).values.mean()


def warm(ctx):
    """Build the step's pivot graph now, so its transients peak before the forward rather than
    on top of it. The graph terms call it, from pre_steps past rendering.mip's (900)."""
    with ctx.model.keep_tracks():
        ctx.pivot_graph()
