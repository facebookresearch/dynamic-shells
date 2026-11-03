# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The live mesh's face normals against `geometry.normal_prior`'s external normal target."""


from torch import Tensor

from dynamic_shells.shared.normal_target import normal_cosine_loss


def mesh_normal_prior_loss(
    mesh_normal: Tensor,
    coverage: Tensor,
    target: Tensor,
    valid: Tensor,
) -> tuple[Tensor, dict]:
    """Mesh raster `normal` vs the target over `valid & coverage`, the only domain difference
    from the depth path."""
    return normal_cosine_loss(mesh_normal, target, valid & coverage, tag="np_mesh")
