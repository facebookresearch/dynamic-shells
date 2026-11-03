# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""View sampling: each view-sampling term makes exactly one global-generator draw, `randperm(B)`."""

import torch


def sample_views(n: int, B: int, device, *, nonpos_all: bool = False) -> torch.Tensor:
    """The first `min(max(n, 1), B)` of `randperm(B)`, or all `B` if `nonpos_all` and `n <= 0`
    (rigid_edge)."""
    k = B if nonpos_all and n <= 0 else min(max(n, 1), B)
    return torch.randperm(B, device=device)[:k]
