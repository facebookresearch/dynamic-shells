# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The mesh's rasterized depth against the mono depth prior.

Compared directly, nothing fitted: `depth_anything_colmap` is divided by the same scale that
normalises the cameras, so it lands in model units (the `gain_med` stat checks it). A fit inside
the objective would make it invariant to exactly what the prior pins down. No scene-scale
divisor either, the dataset already normalises the scene.
`target` is data and always detached; the domain, the coverage and the trim's selection carry
no gradient.
"""

from __future__ import annotations


import torch
from torch import Tensor

from dynamic_shells.shared.frozen import frozen
from dynamic_shells.shared.trimmed import trimmed_l1_loss

#: SoM's disparity epsilon (`flow3d/trainer.py:389-390`). It caps a bogus pixel at 1e5,
#: and changing it changes the meaning of every weight ported from `w_depth_reg`.
DISP_EPS = 1e-5


def prior_domain(
    mesh_depth: Tensor,
    coverage: Tensor,
    target: Tensor,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """(H, W) bool: the mesh drew here and the prior exists (`target > 0`) and is valid.

    Depth 0 is "no data" on both sides and would read as a surface at the camera plane.
    `mesh_depth > 0` is redundant with `coverage` on paper, but the depth has been through
    `dr.antialias`. `valid_mask` is bool or float (thresholded at 0.5). Deliberately no test
    on the residual: that would stop the term fixing its own worst region.
    """
    dom = coverage & (mesh_depth > 0) & (target > 0)
    if valid_mask is not None:
        vm = valid_mask if valid_mask.dtype == torch.bool else valid_mask > 0.5
        dom = dom & vm
    return dom


def depth_residual(mesh_depth: Tensor, target: Tensor) -> Tensor:
    """(H, W) per-pixel disparity residual over the whole frame (uncovered pixels read 1e5):
    the gaussian depth term's comparison (`flow3d/trainer.py:389`), near geometry dominates."""
    return (1.0 / (mesh_depth + DISP_EPS) - 1.0 / (target + DISP_EPS)).abs()


def trimmed_domain_mean(
    resid: Tensor,
    domain: Tensor,
    quantile: float = 0.98,
) -> Tensor:
    """Scalar: mean residual over the domain, the worst `1 - quantile` of the DOMAIN dropped.

    `masked_l1_loss` takes its quantile over the whole frame, where uncovered pixels (1e5)
    would set the threshold and nothing in the domain would ever be trimmed. An empty domain
    gives a zero still attached to `resid`.
    """
    domain = frozen(domain)
    if not bool(domain.any()):
        return resid.sum() * 0.0
    r = resid[domain][:, None]
    return trimmed_l1_loss(r, torch.zeros_like(r), quantile)


def depth_prior_loss(
    mesh_depth: Tensor,
    coverage: Tensor,
    target: Tensor,
    *,
    valid_mask: Tensor | None = None,
    quantile: float = 0.98,
) -> tuple[Tensor, dict]:
    """A rendered view against the prior -> (loss, flat float stats). `target` may be
    (H, W, 1). `gain_med` (median target / mesh depth) is the one to read first: far from
    1.0 the term measures a scale mismatch, not geometry."""
    target = target.detach()
    if target.dim() == 3 and target.shape[-1] == 1:
        target = target[..., 0]

    dom = prior_domain(mesh_depth, coverage, target, valid_mask)
    resid = depth_residual(mesh_depth, target)
    loss = trimmed_domain_mean(resid, dom, quantile)

    with torch.no_grad():
        n = int(dom.sum())
        stats = {
            "mesh_prior_loss": float(loss.detach()),
            "mesh_prior_n": float(n),
            "mesh_prior_coverage": float(coverage.float().mean()),
            "mesh_prior_domain": float(dom.float().mean()),
        }
        if n:
            d_abs = (mesh_depth - target).abs()[dom]
            ratio = target[dom] / mesh_depth[dom].clamp_min(DISP_EPS)
            stats.update(
                {
                    "mesh_prior_resid_med": float(resid[dom].median()),
                    "mesh_prior_resid_p90": float(resid[dom].quantile(0.9)),
                    "mesh_prior_depth_med": float(d_abs.median()),
                    "mesh_prior_depth_p90": float(d_abs.quantile(0.9)),
                    "mesh_prior_gain_med": float(ratio.median()),
                }
            )
    return loss, stats
