# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Adapted from Shape of Motion (flow3d/loss_utils.py).
# Shape of Motion: MIT License, Copyright (c) 2024 Vickie Ye.
"""Trimmed L1 with the empty-keep-set guard, and SoM's masked L1.

For our own terms only: upstream's trimmed calls inside `super().compute_losses`
(SoM's `flow3d/loss_utils.py:101-105`) stay unguarded, so all-off equals stock.
"""

import torch
import torch.nn.functional as F

from dynamic_shells.shared.frozen import frozen


def trimmed_l1_loss(pred, gt, quantile=0.9):
    """Mean L1 over the pixels below the `quantile`-th error percentile.

    `quantile >= 1` trims nothing: the threshold would be the max, and `<` would drop
    every pixel tied at it, which on a saturating residual (a 0/1 mask) is the worst set.
    """
    loss = F.l1_loss(pred, gt, reduction="none").mean(dim=-1)
    if quantile >= 1.0:
        return loss.mean()
    keep = frozen(loss < torch.quantile(loss, quantile))
    # Empty once more than `1 - quantile` of the pixels are exact; a mean over nothing is
    # a NaN that Adam spreads to every parameter.
    return loss[keep].mean() if keep.any() else loss.mean()


def masked_l1_loss(pred, gt, mask, quantile):
    """SoM's `masked_l1_loss` with a mask: the `mask`-weighted mean L1 of the rows below the
    `quantile`-th percentile (every row at `quantile >= 1`), over the kept rows' mask sum."""
    loss = F.l1_loss(pred, gt, reduction="none").mean(dim=-1, keepdim=True)
    keep = frozen((loss < torch.quantile(loss, quantile)).squeeze(-1) if quantile < 1
                  else torch.ones_like(loss, dtype=torch.bool).squeeze(-1))
    return torch.sum((loss * mask)[keep]) / (loss.shape[-1] * torch.sum(mask[keep]) + 1e-8)
