# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Adapted from Gaussian Wrapping (train.py).
"""`1 - <n_render, n_depth>` on the main render."""


from torch import Tensor

from dynamic_shells.rendering.projection import depth_to_view_normal, stencil_valid


def depth_normal_consistency_loss(
    normals: Tensor,          # (B, H, W, 3) view space, straight from the rasterizer
    depths: Tensor,           # (B, H, W, 1) isosurface depth, 0 where no crossing
    Ks: Tensor,               # (B, 3, 3)
    masks: Tensor,            # (B, H, W, 1) the trainer's depth_masks
) -> tuple[Tensor, dict]:
    """`1 - <n_render, n_depth>` over pixels where the depth stencil is complete.

    `|n_render| <= 1`: the kernel writes an alpha-normalised mean of unit normals
    (`render_forward.cu:664-674`), so the loss also penalises intra-pixel normal disagreement.
    Both sides are view-space and camera-facing, so there is no sign flip.
    """
    total = normals.new_zeros(())
    cos_sum = normals.new_zeros(())
    valid_sum = normals.new_zeros(())
    B = normals.shape[0]

    for b in range(B):
        n_render = normals[b]
        n_depth = depth_to_view_normal(depths[b], Ks[b], detach=False)

        valid = stencil_valid(depths[b, ..., 0])
        valid &= masks[b, ..., 0] > 0.5
        valid &= normals[b].norm(dim=-1) > 1e-6

        cos = (n_render * n_depth).sum(dim=-1)
        err = 1.0 - cos

        count = valid.sum().clamp(min=1)
        total = total + (err * valid).sum() / count
        cos_sum = cos_sum + (cos.detach() * valid).sum() / count
        valid_sum = valid_sum + valid.float().mean()

    stats = {
        "depth_normal_cos": float(cos_sum / B),
        "depth_normal_valid_frac": float(valid_sum / B),
    }
    return total / B, stats
