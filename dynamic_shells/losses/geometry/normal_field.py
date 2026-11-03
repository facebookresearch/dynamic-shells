# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Adapted from Gaussian Wrapping (regularization/regularizer/normal_field.py, scene/gaussian_model.py).
"""The per-gaussian oriented normal: its decode, its seed, and its fit to the depth
normal."""


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from dynamic_shells.rendering import ours
from dynamic_shells.rendering.projection import depth_to_view_normal, stencil_valid

NORMALS_LR = 2.5e-2


def decode_normals(gp) -> Tensor:
    """(N, 3) `normalize(dir) * tanh(sign)` of `gp`'s (N, 4) `normals`, in each gaussian's own frame.

    Not unit length: `tanh(sign)` is a learned confidence.
    """
    f = gp.params["normals"]
    return F.normalize(f[:, :3], dim=-1) * torch.tanh(f[:, 3:4])


@torch.no_grad()
def seed_normal_direction(gp) -> Tensor:
    """(N, 3) the thinnest-axis guess, in each gaussian's own frame.

    The LAST minimal axis, unlike upstream's first: equal-scale bg gaussians are built by
    rotating +z onto the point-cloud normal (`init_utils.py:112-118`), so +z is that normal.
    """
    scales = gp.get_scales()
    d = scales.shape[-1]
    idx = (d - 1) - torch.flip(scales, dims=[-1]).argmin(dim=-1)
    return F.one_hot(idx, num_classes=d).to(scales.dtype)


@torch.no_grad()
def ensure_normals(model) -> bool:
    """Allocate each part's (N, 4) `normals` (seed direction, sign 0) if absent. True if any.

    Sign 0 makes every normal the zero vector, so `dL/dw_i = 0` and nothing reaches the
    geometry until the signs move: safe to switch on mid-run.
    """
    added = False
    for gp in model.parts():
        if "normals" in gp.params:
            continue
        scales = gp.get_scales()
        normals = scales.new_zeros(scales.shape[0], 4)
        normals[:, :3] = seed_normal_direction(gp)
        gp.params["normals"] = nn.Parameter(normals)
        added = True
    return added


@torch.no_grad()
def reseed_normals(model) -> int:
    """Re-seed the direction of every never-supervised normal (sign exactly 0). Returns how many.

    Upstream resets at the term's first step. A from-scratch run allocates at step 0, where
    this rewrites the same numbers; a resumed run has no sign-0 rows.
    """
    count = 0
    for gp in model.parts():
        if "normals" not in gp.params:
            continue
        f = gp.params["normals"]
        virgin = f[:, 3] == 0.0
        n = int(virgin.sum())
        if n:
            f[:, :3] = torch.where(virgin[:, None], seed_normal_direction(gp), f[:, :3])
        count += n
    return count


def normal_field_loss(
    model,
    means: Tensor,     # (G, 3) already posed for this timestep
    quats: Tensor,     # (G, 4) wxyz, already posed
    w2c: Tensor,       # (4, 4)
    K: Tensor,         # (3, 3)
    img_wh: tuple[int, int],
    depth: Tensor,     # (H, W, 1) the main render's tau-isosurface depth
    mask: Tensor,      # (H, W, 1) the trainer's depth_masks for this camera
    cfg,
) -> tuple[Tensor, dict]:
    """`1 - <render(n_gaussian), n_depth>`, one extra pass with the view-space normals as
    `colors_precomp` (never clamped, `render_forward.cu:372`) on a zero background.

    Unnormalised, as upstream: the rendered length is alpha * |tanh(sign)| * agreement, so
    the loss also drives the learned confidence; `normal_field_cos` is the pure angle.
    """
    W, H = int(img_wh[0]), int(img_wh[1])

    scales = model.get_scales_all()
    opacities = model.get_opacities_all()
    normals = model.get_normals_all(quats, w2c)

    out = ours.aux_render(model, means, quats, scales, opacities, normals, w2c, K, (W, H),
                          require_depth=False)
    n_render = out["img"]  # (H, W, 3)
    n_depth = depth_to_view_normal(depth, K, detach=False)  # the main render's depth: a second route into the geometry

    valid = stencil_valid(depth[..., 0])
    valid &= mask[..., 0] > 0.5
    valid &= n_depth.norm(dim=-1) > 1e-6

    err = 1.0 - (n_render * n_depth).sum(dim=-1)
    count = valid.sum().clamp(min=1)
    loss = (err * valid).sum() / count

    with torch.no_grad():
        length = n_render.norm(dim=-1)
        cos = (F.normalize(n_render, dim=-1, eps=1e-8) * n_depth).sum(dim=-1)
        stats = {
            "normal_field_cos": float((cos * valid).sum() / count),
            "normal_field_len": float((length * valid).sum() / count),
            "normal_field_valid_frac": float(valid.float().mean()),
        }
    return loss, stats
