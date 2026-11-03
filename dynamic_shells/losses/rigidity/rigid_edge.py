# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Spatial rigidity on the pivot graph, the only term that is not temporal.

The render is an alpha-weighted mean over a pixel's gaussians, so it low-passes exactly
the relative jitter a mesh face (a cross product of three neighbours) amplifies.
"""

from typing import Literal

import torch
from torch import Tensor


#: `preserve` |len - rest|; `stretch` relu(len - rest); `persist` relu(len - kappa * budget), i.e. relu(ratio - kappa)
#: in budget units.
Mode = Literal["preserve", "stretch", "persist"]


def residual(graph, means: Tensor, quats: Tensor, mode: str = "persist",
             kappa: float = 1.0) -> tuple[Tensor, dict[str, float]]:
    """`(resid, stats)`: (E,) per-edge residual of `graph` posed at one timestep, in units of the detached
    budget."""
    p = graph.pose(means, quats)
    length = (p[graph.edge[:, 0]] - p[graph.edge[:, 1]]).norm(dim=-1)
    over = (length - graph.rest).clamp(min=0.0)
    resid = {"preserve": (length - graph.rest).abs(), "stretch": over,
             "persist": (length - kappa * graph.budget).clamp(min=0.0)}[mode]
    with torch.no_grad():
        ratio = length / graph.budget
        stats = {
            "rigid_edge_len": float(length.mean()),
            "rigid_edge_ratio": float(ratio.mean()),
            # the share of edges longer than kappa x budget, on any mode
            "rigid_edge_over_kappa": float((ratio > kappa).float().mean()),
            "rigid_edge_strain": float(((length - graph.rest).abs() / graph.budget).mean()),
            "rigid_edge_over": float((over / graph.budget).mean()),
        }
    return resid / graph.budget, stats
