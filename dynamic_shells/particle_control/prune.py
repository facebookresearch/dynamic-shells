# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Transmittance pruning: cull the gaussians that absorb the least of any training ray.

`score_i` = sum over training rays of `Gt_i * Tprev_i` at the `T_p = tau` crossing: ~0 behind a
saturated `Tprev`, high on the shell; `peak` (the D3DGS refine's unseen-background test) is its max.
- Scored at the render's own `kernel_size`: the dilation's opacity compensation moves every peak,
  so a threshold only means something at the kernel size the model renders with.
- Views are (time, camera) pairs: the gaussians are posed at each view's time, so a gaussian is
  kept if it owns a ray at any frame of the sequence.
- It runs at every density-control round, so each population (fg, bg) has its own per-round cap.
"""


import torch
from torch import Tensor

from dynamic_shells.core.poses import for_each_pose
from dynamic_shells.rendering import ours


@torch.no_grad()
def accumulate(model, views, img_wh, criterion, *, kernel_size) -> Tensor:
    """(G,) criterion over `views` `[(t, w2c, K)]`, the gaussians posed at each `t`.

    `score` (the prune's) a sum over views, `peak` (the D3DGS refine's unseen background) a max: one ray owned
    anywhere. Scales and opacities are the model's current view: mip-filtered outside `raw_view`.
    """
    device = model.fg.params["means"].device
    out = torch.zeros(model.num_gaussians, device=device)
    if not views:
        return out
    wh = (int(img_wh[0]), int(img_wh[1]))
    scales, opacities = model.get_scales_all(), model.get_opacities_all()

    def visit(j, means, quats):
        _, w2c, K = views[j]
        score, peak = ours.accumulate_score(means, quats, scales, opacities, w2c, K, wh, kernel_size=kernel_size)
        if criterion == "peak":
            torch.maximum(out, peak, out=out)
        else:
            out.add_(score)

    for_each_pose(model, [t for t, _, _ in views], visit, device=device)
    return out


def _cap_part(flagged: Tensor, peaks: Tensor, max_frac: float) -> tuple[Tensor, bool]:
    """At most `max_frac` of this population flagged, the lowest peaks first."""
    limit = int(max_frac * flagged.numel())
    if flagged.numel() == 0 or int(flagged.sum()) <= limit:
        return flagged, False
    idx = torch.where(flagged)[0]
    capped = torch.zeros_like(flagged)
    capped[idx[torch.argsort(peaks[idx])[:limit]]] = True
    return capped, True


#: Per round, at most this share of each population (fg, bg) is flagged: a rail; if it binds every round, the threshold
#: is wrong.
MAX_PRUNE_FRAC = 0.10


def prune_mask(peaks: Tensor, num_fg: int, frac: float) -> tuple[Tensor, dict]:
    """(G,) bool, True == remove, fg then bg: the lowest `frac` of the criterion, capped per population."""
    q = min(max(float(frac), 0.0), 1.0)
    thresh = float(torch.quantile(peaks.float(), q)) if q > 0 else -1.0
    flagged, n = peaks <= thresh, peaks.numel()
    peak_max = float(peaks.max()) if n else 0.0
    if peak_max <= 0.0:  # a cloud that scores zero everywhere must not delete itself
        flagged = torch.zeros_like(flagged)
    fg, capped_fg = _cap_part(flagged[:num_fg], peaks[:num_fg], MAX_PRUNE_FRAC)
    bg, capped_bg = _cap_part(flagged[num_fg:], peaks[num_fg:], MAX_PRUNE_FRAC)
    mask = torch.cat([fg, bg], dim=0)
    return mask, {"n_fg": int(fg.sum()), "n_bg": int(bg.sum()), "flagged_frac": float(mask.float().mean()),
                  "peak_median": float(peaks.median()) if n else 0.0, "peak_max": peak_max,
                  "peak_zero_frac": float((peaks <= 0).float().mean()) if n else 0.0,
                  "thresh": thresh, "capped": float(capped_fg or capped_bg)}
