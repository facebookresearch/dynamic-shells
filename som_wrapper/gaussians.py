# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""`ShellGaussianParams`: upstream `GaussianParams` plus the normal feature, the 3D mip filter and
per-gaussian row buffers."""

import torch

from flow3d.params import GaussianParams

from dynamic_shells.losses.geometry.normal_field import decode_normals
from dynamic_shells.rendering.mip import mip_apply

class ShellGaussianParams(GaussianParams):
    """Adopted by `__class__` swap in `ShellSceneModel.from_state_dict`, so it has no `__init__`.

    `get_scales`/`get_opacities` are mip-filtered when a filter is set, raw inside
    `ShellSceneModel.raw_view()`. Buffers in `row_buffers` hold one row per gaussian
    and follow densify/cull.
    """

    min_scale = 0.0
    row_buffers = ()
    _raw = False

    def _scales(self):
        s = super().get_scales()
        return s.clamp_min(self.min_scale) if self.min_scale else s

    def get_scales(self):
        f = None if self._raw else self.mip_filter
        s = self._scales()
        return s if f is None else mip_apply(s, super().get_opacities(), f)[0]

    def get_opacities(self):
        f = None if self._raw else self.mip_filter
        o = super().get_opacities()
        return o if f is None else mip_apply(self._scales(), o, f)[1]

    def add_row_buffer(self, name, t=None, persistent=True):
        self.register_buffer(name, t, persistent=persistent)
        if name not in self.row_buffers:
            self.row_buffers = (*self.row_buffers, name)

    def _resize_rows(self, fn):
        for name in self.row_buffers:
            if (b := getattr(self, name)) is not None:
                setattr(self, name, fn(b))

    def densify_params(self, should_split, should_dup):
        out = super().densify_params(should_split, should_dup)
        self._resize_rows(
            lambda b: torch.cat(
                [b[~should_split], b[should_dup], b[should_split].repeat(2, *[1] * (b.ndim - 1))]
            )
        )
        return out

    def cull_params(self, should_cull):
        out = super().cull_params(should_cull)
        self._resize_rows(lambda b: b[~should_cull])
        return out

    @property
    def mip_filter(self):
        f = getattr(self, "_mip_filter", None)
        if f is not None and f.shape[0] != self.num_gaussians:
            raise RuntimeError(
                f"mip filter has {f.shape[0]} rows for {self.num_gaussians} gaussians; "
                "it was not resized"
            )
        return f

    @property
    def has_mip_filter(self):
        return getattr(self, "_mip_filter", None) is not None

    def set_mip_filter(self, filter_3d):
        f = None if filter_3d is None else filter_3d.reshape(-1, 1).to(self.params["scales"].device)
        if f is not None and f.shape[0] != self.num_gaussians:
            raise ValueError(f"mip filter has {f.shape[0]} rows for {self.num_gaussians} gaussians")
        self.add_row_buffer("_mip_filter", f)

    @property
    def has_normals(self):
        return "normals" in self.params

    def get_normals(self):
        """(N, 3) this part's normals in each gaussian's own frame: `normal_field.decode_normals`."""
        return decode_normals(self)
