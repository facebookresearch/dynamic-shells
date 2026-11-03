# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The `--core.*` modules: the launch settings `scripts/train.py` applies with the run's checkpoint
cadence (`core.trainer`), and the robustness guards (`core.robust`)."""

from dataclasses import dataclass

import torch

from dynamic_shells.plugin.module import Module, register

#: The ours forward inverts scales unguarded; its backward overflows float32
#: below ~3.5e-6 and lands NaN in means/quats/scales.
MIN_SCALE = 1e-5


@register
class Launch(Module):
    """seed, checkpoint cadence, density-control window, frozen-shell phase, low-memory backward, anomaly detection,
    final save, code backup, run lock and warm start from an init run"""

    name, order = "core.trainer", 9000
    service = True

    @dataclass
    class Cfg:
        seed: int = 42
        checkpoint_every: int = 200
        control_epochs: int = 0  # > 0: density control ends at this epoch, not --optim.stop-control-steps
        detect_anomaly: bool = False
        # < 1: from step ceil(FRAC x the fit's steps) the shell is frozen (`shell_frozen`, `core/freeze.py`); 1: never
        freeze_shell_after: float = 0.8333333
        # > 1: the frozen-shell phase lasts SCALE times as long: the fit runs `freeze.run_epochs` (its epochs plus
        # SCALE - 1 times its frozen ones), while the freeze step and every schedule keep its epochs, so the extra
        # epochs come after them, at the fit's final state
        frozen_scale: float = 1.5
        # the mesh and geometry terms keep nothing for the backward and run their forward again there
        # (`Ctx.recompute`), and so does every render pass (`ours.recomputed`): the same losses for less GPU memory
        # and a slower step
        low_memory: bool = False


@register
class Robust(Module):
    """scale floor + non-finite grad scrub"""

    name, order = "core.robust", 5

    @dataclass
    class Cfg:
        on: bool = False

    nonfinite = 0

    def alloc(self, model):
        for p in model.parts():
            p.min_scale = MIN_SCALE

    def setup(self, tr):
        for opt in tr.optimizers.values():
            opt.register_step_pre_hook(self._scrub)

    def _scrub(self, opt, args, kwargs):
        # Non-finite gradient entries are counted and zeroed; Adam still steps on them: its moments decay as for a
        # zero grad.
        for group in opt.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    self.nonfinite = self.nonfinite + (~torch.isfinite(p.grad)).sum()
                    p.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)

    def after_control(self, ctx, ran):
        ctx.stat("ds/core.robust/nonfinite_grad_elems", self.nonfinite)
        self.nonfinite = 0
