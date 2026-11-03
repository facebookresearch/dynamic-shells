# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The external normal target of `geometry.normal_prior` and `mesh.prior_normal`: Lotus when
present, else the monocular depth prior's normals, and the cosine loss against it."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from dynamic_shells.rendering.projection import depth_to_view_normal, stencil_valid

EPS = 1e-8

#: Decoded Lotus -> OpenCV view (x right, y down, z forward): the graphics tangent convention
#: (y up, z out of the screen; a wall facing the lens encodes as (128, 128, 255)) with y and z
#: flipped. Unverified against Lotus output, so `refuse_lotus` and `refuse_lotus_dir` refuse
#: Lotus normals. To verify it, rank the 48 perm/sign choices by mean cosine to
#: `depth_prior_normal` on one real frame; then those two refusals can go.
LOTUS_TO_VIEW: tuple[float, float, float] = (1.0, -1.0, -1.0)
LOTUS_REFUSED = ("{who}: this scene has Lotus normals (normal_lotus/), and LOTUS_TO_VIEW "
                 "(dynamic_shells/shared/normal_target.py) is unverified. Verify it as its comment says, "
                 "or move normal_lotus/ aside to train on the depth prior's normals")


def refuse_lotus_dir(cfg, who: str) -> None:
    """At config time (a module's `check`), before any data loads: raise if the run's data dir has
    `normal_lotus/`, which SoM's iPhone loader reads. With `LOTUS_TO_VIEW` unchecked, a scene that
    gains it would switch the normal priors to a guessed convention without notice."""
    d = getattr(getattr(cfg, "data", None), "data_dir", None)
    if d and (Path(d) / "normal_lotus").is_dir():
        raise RuntimeError(LOTUS_REFUSED.format(who=who))


def refuse_lotus(lotus: Tensor | None, who: str) -> None:
    """`refuse_lotus_dir` for a batch that carries Lotus normals however it got them."""
    if lotus is not None:
        raise RuntimeError(LOTUS_REFUSED.format(who=who))


def lotus_to_view_normal(
    lotus: Tensor,
    signs: tuple[float, float, float] = LOTUS_TO_VIEW,
    perm: tuple[int, int, int] = (0, 1, 2),
) -> Tensor:
    """(H, W, 3) decoded Lotus -> unit view normals,
    `out[..., i] = signs[i] * lotus[..., perm[i]]`."""
    out = lotus[..., list(perm)] * lotus.new_tensor(signs)
    return F.normalize(out, dim=-1, eps=EPS)


def depth_prior_normal(depth_prior: Tensor, K: Tensor) -> Tensor:
    """(H, W) monocular depth -> (H, W, 3) unit view normals, detached.

    Invariant to the prior's scale, not to a shift: the depth must already be fitted to the
    reconstruction, as `batch["depths"]` is.
    """
    return depth_to_view_normal(depth_prior.detach(), K, detach=True)


def normal_target(
    depth_prior: Tensor,
    K: Tensor,
    lotus: Tensor | None = None,
) -> tuple[Tensor, str]:
    """-> (detached (H, W, 3) unit view target, `"lotus"` | `"depth_prior"`).

    The source is returned because the two are different targets under one weight.
    """
    if lotus is not None:
        return lotus_to_view_normal(lotus.detach()), "lotus"
    return depth_prior_normal(depth_prior, K), "depth_prior"


def prior_domain(
    depth_prior: Tensor,
    target: Tensor,
    rendered_depth: Tensor | None = None,
    mask: Tensor | None = None,
) -> Tensor:
    """(H, W) bool: where the target is worth believing. Mesh coverage is ANDed by the caller.

    `depth_prior > 0` with a complete 5-tap stencil; a non-degenerate target (a zero vector
    would score `1 - 0 = 1`, the maximum penalty for no information); `rendered_depth > 0` with
    its stencil, if given (ours writes 0 where a ray has no tau crossing); `mask > 0.5`, if given.
    """
    d = depth_prior.detach()
    if d.dim() == 3:
        d = d[..., 0]
    valid = stencil_valid(d) & (d > 0)
    valid &= target.norm(dim=-1) > 1e-6
    if rendered_depth is not None:
        rd = rendered_depth.detach()
        if rd.dim() == 3:
            rd = rd[..., 0]
        valid &= (rd > 0) & stencil_valid(rd)
    if mask is not None:
        m = mask
        if m.dim() == 3:
            m = m[..., 0]
        valid &= m > 0.5
    return valid


def normal_cosine_loss(
    pred: Tensor,
    target: Tensor,
    valid: Tensor,
    tag: str = "normal_prior",
) -> tuple[Tensor, dict]:
    """`mean over valid of (1 - <n_pred, n_target>)` -> (loss, stats); stats are 0 on no pixel.

    `pred` is normalised: the other side is data, so a short prediction says nothing about it.
    No `abs()`: the mesh raster already resolves winding, and with `abs` a surface facing
    exactly backwards would be free. Read the median angle, not the loss: `1 - cos` is
    quadratic in small angles.
    """
    p = F.normalize(pred, dim=-1, eps=EPS)
    t = target.detach()
    cos = (p * t).sum(dim=-1)
    err = 1.0 - cos
    loss = (err * valid).sum() / valid.sum().clamp(min=1).to(err.dtype)

    with torch.no_grad():
        n = int(valid.sum())
        if n:
            c = cos[valid]
            deg = torch.rad2deg(torch.acos(c.clamp(-1, 1)))
            stats = {
                f"{tag}_loss": float(loss),
                f"{tag}_cos": float(c.mean()),
                f"{tag}_deg_med": float(deg.median()),
                f"{tag}_deg_p90": float(deg.quantile(0.9)),
                f"{tag}_valid_frac": float(valid.float().mean()),
            }
        else:
            stats = {
                f"{tag}_loss": 0.0, f"{tag}_cos": 0.0, f"{tag}_deg_med": 0.0,
                f"{tag}_deg_p90": 0.0, f"{tag}_valid_frac": 0.0,
            }
    return loss, stats
