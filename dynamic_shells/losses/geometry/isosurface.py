# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""`|T^-1(tau1) - T^-1(tau2)|` of the whole scene, two extra `ours` renders per sampled view."""


import torch
from torch import Tensor

from dynamic_shells.rendering import ours
from dynamic_shells.rendering.projection import normal_thickness_factor
from dynamic_shells.shared.frozen import frozen

def sample_tau_pair_maps(
    height: int,
    width: int,
    device,
    tau_lo: float,
    tau_hi: float,
    min_gap: float,
) -> tuple[Tensor, Tensor]:
    """Per-pixel `(tau1 < tau2)` maps: two iid uniforms sorted, kept `min_gap` apart, in the
    band where the kernel resolves a crossing (it gates on `T <= tau - 0.05`)."""
    lo = max(float(tau_lo), ours.TAU_MIN)
    hi = min(float(tau_hi), ours.TAU_MAX)
    gap = max(float(min_gap), 0.0)
    if hi - lo < gap:  # a degenerate config band, repaired rather than raised
        lo, hi = ours.TAU_MIN, ours.TAU_MAX
    u = lo + (hi - lo) * torch.rand(2, height, width, device=device)
    tau1 = torch.minimum(u[0], u[1])
    tau2 = torch.maximum(u[0], u[1])
    tau2 = torch.where(tau2 - tau1 < gap, torch.clamp(tau1 + gap, max=hi), tau2)
    return tau1.contiguous(), tau2.contiguous()


def tau_gap(model, means, quats, scales, opacities, w2c, K, img_wh, mask, cfg, prefix):
    """`| T^-1(tau1) - T^-1(tau2) |` over pixels where both crossings (and `mask`) exist.

    Unnormalised, in raw world depth units: `w` carries the scene's units.
    Gradients reach the gaussians through the level set, which the kernel's backward
    differentiates tau-independently.
    """
    W, H = int(img_wh[0]), int(img_wh[1])
    device = means.device
    colors = torch.zeros(means.shape[0], 3, device=device, dtype=means.dtype)

    tau1, tau2 = sample_tau_pair_maps(H, W, device, cfg.tau_lo, cfg.tau_hi, cfg.min_gap)

    def _render(tau_map: Tensor) -> dict:
        return ours.aux_render(model, means, quats, scales, opacities, colors, w2c, K, (W, H),
                               require_depth=True, tau_map=tau_map)

    far_out = _render(tau1)   # the lower tau is crossed later along the ray
    near_out = _render(tau2)
    far, near = far_out["depth"][..., 0], near_out["depth"][..., 0]

    valid = (far > 0) & (near > 0) & torch.isfinite(far) & torch.isfinite(near)
    if mask is not None:
        valid &= mask[..., 0] > 0.5

    # Normal-corrected; the weight is detached: a live one would let the optimiser tilt normals instead of thinning.
    factor, accepted = normal_thickness_factor(near_out["normal"].detach(), K, cfg.cos_min)
    gap = (far - near).abs() * factor
    valid &= accepted

    valid = frozen(valid)
    if bool(valid.any()):
        loss = gap[valid].mean()
        median_gap = float(gap.detach()[valid].median())
    else:
        loss = (far * 0.0).sum()  # zero, but still attached to the graph
        median_gap = 0.0

    return loss, {
        f"{prefix}median_gap": median_gap,
        f"{prefix}valid_frac": float(valid.float().mean()),
    }
