# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The `--shared.*` services, active only when a module `requires` them: the canonical pivot graph
(its math in `pivot_graph.py`) and the training cameras by timestep."""

import functools
from dataclasses import dataclass
from typing import Literal

import torch
from loguru import logger as guru
from torch import Tensor

from dynamic_shells.milo.pivots import require_normals
from dynamic_shells.shared import frozen, pivot_graph
from dynamic_shells.plugin.ctx import REGION_CONTEXTS, trainer_member
from dynamic_shells.plugin.module import Module, register

if frozen.region not in REGION_CONTEXTS:  # low-memory regions replay their size-setting selections
    REGION_CONTEXTS.append(frozen.region)


@register
class CameraCache(Module):
    """training cameras by timestep (and camera, on a rig), for the prune, the mesh carve and the
    mesh clustering

    SoM's trainer never sees the dataset, so its cameras are accumulated from the batches, keyed by
    timestep. Exact, because upstream reads `batch["w2cs"]` directly and does not optimise them
    unless a ckpt carries `camera_poses`; each observation refreshes its entries anyway. A
    multi-view trainer lists its rig (`tr.rig()`), which seeds every view at setup, keyed by
    `(timestep, camera)` like the batches' `cams`. A frozen shell (the trainer's `shell_frozen`) keeps
    the views it was built from.
    """

    name, order = "shared.camera_cache", 1
    service = True
    Cfg = None

    def __init__(self, cfg=None) -> None:
        super().__init__(cfg)
        self._cams: dict[int | tuple[int, int], tuple[Tensor, Tensor]] = {}
        self.img_wh: tuple[int, int] | None = None

    def __len__(self) -> int:
        return len(self._cams)

    def setup(self, tr):  # a restored cache is on the CPU
        self._cams = {t: (w.to(tr.device), k.to(tr.device)) for t, (w, k) in self._cams.items()}
        if hasattr(tr, "rig") and not self._cams:
            for t, cam, w2c, K in tr.rig():
                self._cams[(int(t), int(cam))] = (w2c.to(tr.device), K.to(tr.device))

    def extra_state(self):  # never empty: `ShellSceneModel.bind` decides statefulness before any batch
        return {"img_wh": self.img_wh, "cams": {t: (w.cpu(), k.cpu()) for t, (w, k) in self._cams.items()}}

    def load_extra_state(self, d):
        self.img_wh, self._cams = d["img_wh"], dict(d["cams"])

    def pre_step(self, ctx):
        if trainer_member(ctx, "shell_frozen", False):
            return
        b = ctx.batch
        self.observe(b["ts"], b["w2cs"], b["Ks"], (b["imgs"].shape[2], b["imgs"].shape[1]), b.get("cams"))

    @torch.no_grad()
    def observe(self, ts: Tensor, w2cs: Tensor, Ks: Tensor, img_wh, cams: Tensor | None = None) -> None:
        """`ts` (B,), `w2cs` (B, 4, 4), `Ks` (B, 3, 3); `cams` (B,) on a rig."""
        self.img_wh = (int(img_wh[0]), int(img_wh[1]))
        keys = ts.detach().cpu().tolist()
        if cams is not None:
            keys = list(zip(keys, cams.detach().cpu().tolist()))
        for i, k in enumerate(keys):
            key = (int(k[0]), int(k[1])) if cams is not None else int(k)
            self._cams[key] = (w2cs[i].detach().clone(), Ks[i].detach().clone())

    def views(self, stride: int = 1) -> list[tuple[int, Tensor, Tensor]]:
        """`(timestep, w2c, K)` sorted by timestep (then camera), so `stride` subsamples uniformly in time."""
        keys = sorted(self._cams)
        return [(k[0] if isinstance(k, tuple) else k, *self._cams[k]) for k in keys[:: max(int(stride), 1)]]


@register
class PivotGraphService(Module):
    """canonical pivot graph

    Built by the first `ctx.pivot_graph()` of a step, from a graph term's pre_step
    (`warm`) or else inside its caller's gate, then rebuilt every `REBUILD_EVERY` steps.
    Dropped after every control round: densify/cull renumber the gaussians, and a matched
    split-and-cull keeps the count.
    """

    name, order = "shared.pivot_graph", 2
    service = True
    REBUILD_EVERY = 500

    @dataclass
    class Cfg:
        n_pivots: int = 2
        std_factor: float = 3.0
        split_fg_bg: Literal["off", "separate", "drop"] = "off"  # no edge joins fg and bg (`tets.SPLITS`)

    def __init__(self, cfg=None) -> None:
        super().__init__(cfg)
        self.graph: pivot_graph.PivotGraph | None = None
        self.next_rebuild = 0

    def extra_state(self):  # never empty: `ShellSceneModel.bind` runs before the first build
        return {"next_rebuild": self.next_rebuild}

    def load_extra_state(self, d):
        self.next_rebuild = d["next_rebuild"]

    def setup(self, tr):
        require_normals(tr.model, "the pivot-graph terms")

    def get(self, model, step: int, frozen: bool = False) -> pivot_graph.PivotGraph:
        c = self.cfg
        due = step >= self.next_rebuild and not frozen  # a frozen shell keeps its graph
        if self.graph is None or due:  # not checkpointed: a resume builds, the schedule stays
            self.graph = pivot_graph.PivotGraph.build(model, c.n_pivots, c.std_factor, c.split_fg_bg)
            if due:
                self.next_rebuild = step + self.REBUILD_EVERY
            guru.info(f"Pivot graph @ {step}: {self.graph.edge.shape[0]} edges over "
                      f"{self.graph.gauss.shape[0]} canonical pivots")
        return self.graph

    def pre_step(self, ctx):
        # Not a closure over ctx: stored on ctx it would make a cycle, and each step's renders
        # (up to tens of GB) would wait for a full GC pass.
        ctx.pivot_graph = functools.partial(self.get, ctx.model, ctx.step, trainer_member(ctx, "shell_frozen", False))

    def control(self, ctx, edits):
        self.pre_step(ctx)

    def after_control(self, ctx, ran):
        if ran:
            self.graph, self.next_rebuild = None, 0
