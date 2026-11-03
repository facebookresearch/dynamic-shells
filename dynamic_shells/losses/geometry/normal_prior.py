# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Normal-from-rendered-depth against an EXTERNAL normal target (`shared/normal_target.py`,
shared with the mesh term `mesh.prior_normal`).

Every other normal term compares two things the gaussians produced; this one compares against
data. The target is Lotus (`batch["normals"]`, iPhone only) when present, else finite
differences of the monocular depth prior through the same `depth_to_view_normal` stencil as the
prediction, so the two share the pixel-centre convention exactly. It is always detached: the
gradient can only go into the geometry.

Conventions:
`depth_to_view_normal` and the mesh raster's `normal` are VIEW space and camera-facing, the
latter independent of winding; `flow3d.data.utils.normal_from_depth_image` and
`normal_utils._depth_to_normal` are WORLD space and not interchangeable with them.

A smooth bias in the monocular depth (a slanted wall predicted flat) passes into the fallback
target unseen.
"""


from torch import Tensor

from dynamic_shells.rendering.projection import depth_to_view_normal
from dynamic_shells.shared.normal_target import normal_cosine_loss


def depth_normal_prior_loss(
    rendered_depth: Tensor,
    K: Tensor,
    target: Tensor,
    valid: Tensor,
) -> tuple[Tensor, dict]:
    """Normal-from-RENDERED-depth vs the target, not detached: it is the only side with a
    gradient. Build `valid` with `prior_domain(..., rendered_depth=rendered_depth)`."""
    pred = depth_to_view_normal(rendered_depth, K, detach=False)
    return normal_cosine_loss(pred, target, valid, tag="np_depth")
