# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Marched-mesh depth and normal against the main render's tau-surface depth:
MILo's two mesh-in-the-loop terms."""


import torch
from torch import Tensor

from dynamic_shells.rendering.projection import depth_to_view_normal, stencil_valid


def depth_normal_terms(
    out: dict,            # mesh raster: depth (H, W, 1), coverage, normal, faces_drawn
    gauss_depth: Tensor,  # (H, W, 1) the target
    depth_mask: Tensor,   # (H, W, 1)
    fg_mask: Tensor,      # (H, W)
    K: Tensor,
    *,
    normal: bool = True,
) -> tuple[Tensor, Tensor, dict[str, float]]:
    """`(depth, normal, stats)` on one view: unweighted 0-d terms, bare stats.

    Depth is `log1p |residual|` (the scene is O(1), so it only bites on hull outliers); normal
    is `1 - |cos|`, since marching gives no consistent winding. `normal=False` gives a 0 normal.
    """
    mesh_depth = out["depth"][..., 0]
    target = gauss_depth[..., 0]
    valid = out["coverage"] & (target > 0) & (depth_mask[..., 0] > 0.5)
    is_fg = fg_mask > 0.5
    resid = (mesh_depth - target).abs()
    d_term = (torch.log1p(resid) * valid).sum() / valid.sum().clamp(min=1)
    n_term = mesh_depth.new_zeros(())
    if normal:
        n_depth = depth_to_view_normal(gauss_depth, K, detach=False)
        nvalid = valid & stencil_valid(target) & (n_depth.norm(dim=-1) > 1e-6)
        cos = (out["normal"] * n_depth).sum(dim=-1)
        n_term = ((1.0 - cos.abs()) * nvalid).sum() / nvalid.sum().clamp(min=1)
    with torch.no_grad():
        r = resid[valid]
        stats = {"mesh_coverage": float(out["coverage"].float().mean()),
                 "mesh_faces_drawn": float(int(out["faces_drawn"].sum())),
                 "mesh_depth_p90": float(r.quantile(0.9)) if r.numel() else 0.0,
                 "mesh_valid_frac": float(valid.float().mean())}
        for tag, m in (("", valid), ("_fg", valid & is_fg), ("_bg", valid & ~is_fg)):
            rr = resid[m]
            stats[f"mesh_depth_med{tag}"] = float(rr.median()) if rr.numel() else 0.0
    return d_term, n_term, stats
