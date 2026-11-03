# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The `--rigidity.*` modules: flags (`Cfg`), `requires` and trainer hooks; the math of
`--rigidity.<leaf>.*` is in `<leaf>.py`."""

from dataclasses import dataclass
from functools import partial

from dynamic_shells.losses.rigidity import rigid_edge
from dynamic_shells.shared.pivot_graph import warm
from dynamic_shells.shared.sampling import sample_views
from dynamic_shells.plugin.module import Module, register


@register
class RigidEdge(Module):
    """pivot-graph edge rigidity"""

    name, order = "rigidity.rigid_edge", 1080
    requires = ("shared.pivot_graph",)

    @dataclass
    class Cfg:
        w: float = 0.0
        mode: rigid_edge.Mode = "persist"
        kappa: float = 1.0

    def pre_step(self, ctx):
        warm(ctx)

    def loss(self, ctx):
        """Every view of the batch, in the order of the one `randperm` draw each view-sampling term makes; each edge
        judged by its worst view (`reduce_views`)."""
        c, graph, ts = self.cfg, ctx.pivot_graph(), ctx.batch["ts"]
        ids = sample_views(0, ctx.batch["imgs"].shape[0], ts.device, nonpos_all=True)
        if graph.edge.shape[0] == 0:
            return None
        means, quats = (x.transpose(0, 1) for x in ctx.model.compute_poses_all(ts))
        per_view = []
        for i in ids.tolist():  # each view a recompute region (with --core.trainer.low-memory: one view at a time)
            resid, stats = ctx.recompute(partial(rigid_edge.residual, graph, means[i], quats[i], c.mode, c.kappa))
            per_view.append(resid)
            ctx.stats(self.name, stats, "rigid_edge_")
        return self.weighted(ctx, graph.reduce_views(per_view))
