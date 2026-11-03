# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The frozen-shell phase (`--core.trainer.freeze-shell-after FRAC`) of the fit loop's hosts: SoM's
`ShellsTrainer` and the D3DGS `RefineHost`. From step ceil(FRAC x the fit's steps) the host's `shell_frozen` is
True, which milo, the pivot graph and the camera cache honour (`plugin/contract.py`): milo keeps the tets of its
last rebuild (no Delaunay, no tearing, no re-anchor) and writes live.npz once, at the end, from them; the pivot
graph and the cached views are kept. The tracker keeps its own `shell_frozen` (frozen after frame 0)."""

import math

from loguru import logger as guru


def freeze_step(frac: float, total: int) -> int | None:
    """The first frozen step of a fit of `total` steps; None (never) for `frac >= 1`."""
    if not 0.0 <= frac <= 1.0:
        raise ValueError(f"--core.trainer.freeze-shell-after {frac}: a fraction of the fit's steps in [0, 1]")
    if frac >= 1.0:
        return None
    return max(0, math.ceil(round(float(frac) * int(total), 6)))


def run_epochs(cfg) -> int:
    """The epochs a fit runs: `num_epochs`, plus `core.trainer.frozen_scale - 1` times its frozen phase
    (`num_epochs x (1 - freeze_shell_after)`, rounded). The freeze step and every schedule (D3DGS's lr decay) keep
    `num_epochs`, so the extra epochs come after them, at the fit's final state. A cfg without `core.trainer` (the
    tracker's) runs `num_epochs`."""
    n, t = int(cfg.num_epochs), getattr(getattr(cfg, "core", None), "trainer", None)
    scale = float(getattr(t, "frozen_scale", 1.0)) if t is not None else 1.0
    if scale == 1.0:
        return n
    if scale < 1.0:
        raise ValueError(f"--core.trainer.frozen-scale {scale}: the frozen phase only gets longer (>= 1)")
    if t.freeze_shell_after >= 1.0:
        raise ValueError(f"--core.trainer.frozen-scale {scale} needs a frozen phase (--core.trainer.freeze-shell-after < 1)")
    return n + round((scale - 1.0) * n * (1.0 - float(t.freeze_shell_after)))


def update(host, total: int) -> None:
    """`host.shell_frozen` at `host.global_step`, from its cfg's `core.trainer.freeze_shell_after`; logs the
    freeze once. A host without a cfg never freezes."""
    cfg = getattr(host, "cfg", None)
    at = None if cfg is None else freeze_step(cfg.core.trainer.freeze_shell_after, total)
    frozen = at is not None and host.global_step >= at
    if frozen and not getattr(host, "shell_frozen", False):
        guru.info(f"shell frozen at step {host.global_step}: freeze step {at} = ceil("
                  f"{cfg.core.trainer.freeze_shell_after} x {total} fit steps)")
    host.shell_frozen = frozen
    host.shell_freeze_step = at  # the first frozen step (None: never), which milo reads
