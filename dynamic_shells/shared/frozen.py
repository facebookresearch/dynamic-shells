# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Selections that a low-memory recompute region's two runs share (`Ctx.recompute`, `--core.trainer.low-memory`).

A region's forward runs again in the backward to rebuild the tensors it saved. A forward that is not bitwise
reproducible (nvdiffrast's antialias adds with atomics) can move one pixel across a threshold, and a selection that
sets a tensor's size (`x[mask]`, a quantile's kept set) then has another size in the backward than in the forward,
which PyTorch refuses ("The expanded size of the tensor ... must match"). A mask passed through `frozen` is recorded in
the forward and replayed in the recompute, so both runs select the same entries. Outside a region, so always without
`--core.trainer.low-memory`, `frozen(mask)` is `mask`."""

from contextlib import contextmanager

from torch import Tensor

#: The running region's masks: a list while its forward records, an iterator while its recompute replays; else None.
_LOG = [None]


def frozen(mask: Tensor) -> Tensor:
    """`mask`; in a region's recompute, the mask its forward passed here at the same point."""
    log = _LOG[0]
    if log is None:
        return mask
    if isinstance(log, list):
        log.append(mask)
        return mask
    return next(log)


@contextmanager
def _use(log):
    prev, _LOG[0] = _LOG[0], log
    try:
        yield
    finally:
        _LOG[0] = prev


def region():
    """A new region's (forward, recompute) context managers: the forward records its `frozen` masks, the recompute
    replays them, in order."""
    log = []

    @contextmanager
    def replay():
        with _use(iter(log)):
            yield

    return _use(log), replay()
