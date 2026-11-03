# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The fit loop both upstreams train in: SoM's fit (`som_wrapper.trainer.ShellsTrainer`) and the D3DGS refine
(`d3dgs_wrapper.refine.RefineHost`). An epoch takes the steps its host draws; a step is

    forward (renders, upstream loss, + the step-stage module terms) -> backward -> optimizer step
        -> density control (the modules' edits, then after_control) -> a checkpoint when one is due

The host is the per-upstream adapter (`Host`): what a step draws, its forward and loss, the optimizer and its
schedule, density control, logging and the run state. The module hooks run inside the host's methods, through
`plugin/hooks.py` (`ShellsTrainer` keeps its own forward, whose terms run after upstream's step state is reset).
The D3DGS tracker keeps its own loop: their `train()` re-stated, frame by frame (`d3dgs_wrapper/track.py`).
"""

from collections.abc import Iterable
from typing import Any, Protocol

from torch import Tensor


class Host(Protocol):
    """The adapter `fit` drives, on top of `plugin/contract.py`'s `Trainer`."""

    epoch: int  # epochs finished; `end_epoch` advances it
    global_step: int  # steps finished; `control` advances it

    def begin_epoch(self) -> None: ...  # SoM: `set_epoch` (control end, held checkpoint); refine: the lr decay
    def batches(self) -> Iterable[Any]: ...  # the epoch's steps: SoM's DataLoader; the refine's (frame, camera) draws
    def forward(self, batch) -> Tensor: ...  # ◆ pre_step, renders, upstream loss + step terms: the total
    def optimize(self) -> None: ...  # every optimizer (and lr scheduler) steps; grads cleared
    def control(self) -> None: ...  # ◆ density control with the modules' edits, after_control, logs, step count
    def checkpoint(self) -> None: ...  # ◆ the periodic checkpoint, when due (after_save)
    def end_epoch(self) -> None: ...  # SoM: validation; refine: the timed checkpoint
    def finish(self) -> None: ...  # ◆ the last checkpoint (after_save)


def step(host: Host, batch) -> Tensor:
    """One step on `batch`; -> its total loss."""
    loss = host.forward(batch)
    loss.backward()
    host.optimize()
    host.control()
    host.checkpoint()
    return loss


def fit(host: Host, epochs: int) -> None:
    """Train `host` from its current epoch through `epochs`, then its last checkpoint."""
    while host.epoch < epochs:
        host.begin_epoch()
        for batch in host.batches():
            step(host, batch)
        host.end_epoch()
    host.finish()
