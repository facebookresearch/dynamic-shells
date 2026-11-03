# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The `--particle-control.*` modules: flags (`Cfg`), `requires` and trainer hooks; the math
of `--particle-control.<leaf>.*` is in `<leaf>.py`."""

import time
from dataclasses import dataclass
from typing import Literal

import torch
from loguru import logger as guru

from dynamic_shells.particle_control import prune
from dynamic_shells.rendering import ours
from dynamic_shells.plugin.module import Module, register


@register
class Cap(Module):
    """Gaussian cap"""

    name, order = "particle_control.cap", 30
    upstreams = ("som",)

    @dataclass
    class Cfg:
        # 0: none. Else no densification round takes the Gaussian count past it; the round keeps its candidates
        # by gradient, highest first. A GPU-memory setting: a scene that would grow past it differs from the paper.
        max_gaussians: int = 0

    @classmethod
    def enabled(cls, c) -> bool:
        return c.max_gaussians > 0

    def control(self, ctx, edits):
        if edits.phase == "densify":
            edits.limit = self.cfg.max_gaussians - ctx.model.num_gaussians


@register
class Prune(Module):
    """transmittance prune"""

    name, order = "particle_control.prune", 20
    requires = ("shared.camera_cache", "rendering.ours")
    upstreams = ("som", "d3dgs.refine")  # the D3DGS tracker's modules join after its density control

    @dataclass
    class Cfg:
        mode: Literal["off", "frac"] = "off"  # frac: the lowest `frac` of the score (`prune.py`), over all cached views
        frac: float = 0.05
        # A static schedule: no round during densification; rounds at these positions of the window [density
        # control's end, the shell freeze] instead (a static fit's 18k / 22k / 26k between its densification end 15k
        # and its mesh start 27k). Same rule (`mode`, `frac`, caps) per round; nothing after the freeze.
        after_densify: bool = False
        after_densify_at: str = "0.25,0.575,0.925"

    @classmethod
    def enabled(cls, c) -> bool:
        return c.mode != "off"

    def setup(self, tr):
        self.cameras = next(m for m in tr.active if m.name == "shared.camera_cache")

    @torch.no_grad()
    def compute(self, model, num_fg, kernel_size):
        c, cams = self.cfg, self.cameras
        views = cams.views()
        if not views or cams.img_wh is None:
            return None, {}
        start = time.perf_counter()
        peaks = prune.accumulate(model, views, cams.img_wh, "score", kernel_size=kernel_size)
        mask, stats = prune.prune_mask(peaks, num_fg, c.frac)
        return mask, {**stats, "views": len(views), "seconds": time.perf_counter() - start}

    def control(self, ctx, edits):
        if edits.phase != "cull" or self.cfg.after_densify:
            return
        m = ctx.model
        assert not m.in_raw_view, "prune scores the cloud as rendered, mip filter applied"
        mask, s = self.compute(m, m.num_fg_gaussians, **ours.knobs(m, "kernel_size"))
        if mask is None:
            return
        edits.cull = mask
        ctx.stats(self.name, s)
        guru.info(f"prune: {s['n_fg']} fg + {s['n_bg']} bg flagged over {s['views']} views (peak median "
                  f"{s['peak_median']:.2e}, {s['peak_zero_frac']:.1%} at zero"
                  f"{', CAPPED' if s['capped'] else ''}) in {s['seconds']:.2f}s")

    def after_control(self, ctx, ran):
        """`after_densify`: once densification is over, one prune round at each scheduled step before the freeze,
        through the trainer's `cull_rows` (which refuses after the freeze). The steps are a pure function of the
        schedule (control end = min(control epochs x steps per epoch, upstream's stop_control_steps); the freeze
        step), so a resume recomputes them: rounds before the first step seen were done before the checkpoint."""
        c, tr = self.cfg, ctx.tr
        if not c.after_densify or getattr(tr, "shell_frozen", False):
            return
        cull, freeze = getattr(tr, "cull_rows", None), getattr(tr, "shell_freeze_step", None)
        if cull is None or freeze is None:
            return
        if not hasattr(self, "_post_steps"):
            loader = getattr(tr, "loader", None)
            if loader is not None:  # SoM: densification ends with density control
                end = getattr(tr, "control_epochs", 0) * len(loader)
                orig = getattr(getattr(tr.cfg, "optim", None), "stop_control_steps", None)
                end = min(end, orig) if orig else end
            else:  # the D3DGS fit never densifies: its window starts at step 0
                end = 0
            fr = [float(x) for x in c.after_densify_at.split(",") if x.strip()]
            self._post_end = end
            self._post_steps = (sorted({end + max(1, round(f * (freeze - end))) for f in fr if 0 < f < 1})
                                if freeze > end else [])
            self._post_done = {s for s in self._post_steps if s < ctx.step}
            guru.info(f"prune after densification: rounds at steps {self._post_steps} (densification end {end}, freeze "
                      f"{freeze}); already done before step {ctx.step}: {sorted(self._post_done)}")
        if ctx.step < self._post_end:
            return
        due = [s for s in self._post_steps if s <= ctx.step and s not in self._post_done]
        if not due:
            return
        self._post_done.update(due)  # before the cull: cull_rows re-enters after_control
        m = ctx.model
        mask, s = self.compute(m, m.num_fg_gaussians, **ours.knobs(m, "kernel_size"))
        if mask is None or not bool(mask.any()):
            return
        guru.info(f"prune (after densification) @ {ctx.step}: {s['n_fg']} fg + {s['n_bg']} bg flagged over "
                  f"{s['views']} views (peak median {s['peak_median']:.2e}{', CAPPED' if s['capped'] else ''})")
        ctx.stats(self.name, s)
        cull(mask)
