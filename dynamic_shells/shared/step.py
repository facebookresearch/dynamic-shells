# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The step's tensors every geo term and milo read, rebuilt once per step."""

from types import SimpleNamespace

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint


def step_masks(batch, has_bg: bool) -> Tensor:
    """(B, H, W, 1) upstream's per-pixel mask onto its white bg: `valid_masks` with a
    background, else `masks` (which upstream multiplied by `valid_masks` in place)."""
    return (batch.get("valid_masks", torch.ones_like(batch["imgs"][..., 0])) if has_bg
            else batch["masks"])[..., None]


def step_inputs(ctx) -> SimpleNamespace:
    """The tensors the geo terms read (cameras, posed means and quats, rendered depth and normal, masks),
    rebuilt once per step from `ctx.batch` and `ctx.rendered_all` (cached as `ctx.geo_inputs`)."""
    if getattr(ctx, "geo_inputs", None) is not None:
        return ctx.geo_inputs
    m, b = ctx.model, ctx.batch
    means, quats = (x.transpose(0, 1) for x in checkpoint(m.compute_poses_all, b["ts"],
                                                           use_reentrant=False))
    r = ctx.rendered_all
    ctx.geo_inputs = SimpleNamespace(
        B=b["imgs"].shape[0], img_wh=b["imgs"].shape[2:0:-1], ts=b["ts"], w2cs=b["w2cs"],
        Ks=b["Ks"], masks=b["masks"], means=means, quats=quats, depth=r["depth"],
        normal=r["normal"], depth_masks=step_masks(b, m.has_bg) * r["depth_valid"],
        device=means.device)
    return ctx.geo_inputs
