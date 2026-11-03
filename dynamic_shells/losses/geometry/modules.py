# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The `--geometry.*` modules: flags (`Cfg`), `requires` and trainer hooks; the math of
`--geometry.<leaf>.*` is in `<leaf>.py`."""

from dataclasses import dataclass

from loguru import logger as guru

from dynamic_shells.losses.geometry import depth_normal, isosurface, normal_field, normal_prior
from dynamic_shells.shared.normal_target import normal_target, prior_domain, refuse_lotus, refuse_lotus_dir
from dynamic_shells.shared.sampling import sample_views
from dynamic_shells.shared.step import step_inputs, step_masks
from dynamic_shells.plugin.module import Module, register


@register
class DepthNormal(Module):
    """depth-normal consistency"""

    name, order = "geometry.depth_normal", 1010
    requires = ("rendering.ours",)

    @dataclass
    class Cfg:
        w: float = 0.0

    def loss(self, ctx):
        s = step_inputs(ctx)
        total, stats = depth_normal.depth_normal_consistency_loss(s.normal, s.depth, s.Ks, s.depth_masks)
        ctx.stats(self.name, stats, "depth_normal_")
        return self.weighted(ctx, total)


@register
class Isosurface(Module):
    """isosurface gap"""

    name, order = "geometry.isosurface", 1030
    requires = ("rendering.ours",)
    prefix = "iso_"

    @dataclass
    class Cfg:
        w: float = 0.0
        num_views: int = 1
        tau_lo: float = 0.1
        tau_hi: float = 0.95
        min_gap: float = 1e-3
        cos_min: float = 0.5
        # True: the loss waits for density control to end, once densification has settled, as the mesh's
        # depth-normal terms always do (`mesh.depth_normal`).
        after_control: bool = False

    def loss(self, ctx):
        c, m = self.cfg, ctx.model
        if c.after_control and not ctx.tr.control_over:
            return None
        if c.after_control and not getattr(self, "_started", False):
            self._started = True
            guru.info(f"{self.name}: density control is over, the loss starts at step {ctx.step}")
        s = step_inputs(ctx)
        ids = sample_views(c.num_views, s.B, s.device)
        total = ctx.view_mean(self.name, ids, lambda i: isosurface.tau_gap(
            m, s.means[i], s.quats[i], m.get_scales_all(), m.get_opacities_all(), s.w2cs[i], s.Ks[i], s.img_wh,
            s.depth_masks[i], c, self.prefix), self.prefix)
        return self.weighted(ctx, total)


@register
class NormalField(Module):
    """learned normal field"""

    name, order = "geometry.normal_field", 1060
    requires = ("rendering.ours",)
    lrs = {"fg.normals": normal_field.NORMALS_LR, "bg.normals": normal_field.NORMALS_LR}
    _reseeded = False

    @dataclass
    class Cfg:
        w: float = 0.0
        num_views: int = 1

    def alloc(self, model):
        if normal_field.ensure_normals(model):
            guru.info(f"Allocated the learned normal field on {model.num_gaussians} gaussians "
                      "(shortest local axis, sign 0)")

    def loss(self, ctx):
        c, m = self.cfg, ctx.model
        s = step_inputs(ctx)
        if not self._reseeded:
            self._reseeded = True
            if n := normal_field.reseed_normals(m):
                guru.info(f"Re-seeded {n} never-supervised normal directions at step {ctx.step}")
        ids = sample_views(c.num_views, s.B, s.device)
        total = ctx.view_mean(self.name, ids, lambda i: normal_field.normal_field_loss(
            m, s.means[i], s.quats[i], s.w2cs[i], s.Ks[i], s.img_wh, s.depth[i], s.depth_masks[i],
            c), "normal_field_")
        return self.weighted(ctx, total)


@register
class NormalPrior(Module):
    """depth-normal vs an external normal prior (Lotus, else mono depth)"""

    name, order = "geometry.normal_prior", 1020
    upstreams = ("som",)  # a monocular depth or normal prior

    @dataclass
    class Cfg:
        w: float = 0.0

    @classmethod
    def check(cls, cfg):
        refuse_lotus_dir(cfg, cls.name)  # before data loads; `loss` checks the batch too

    def loss(self, ctx):
        b, B, lotus = ctx.batch, len(ctx.rendered), ctx.batch.get("normals")
        refuse_lotus(lotus, self.name)
        masks = step_masks(b, ctx.model.has_bg)
        total = 0.0
        for i, out in enumerate(ctx.rendered):
            depth, K, prior = out["depth"][0], b["Ks"][i], b["depths"][i]
            target, source = normal_target(prior, K, lotus=None if lotus is None else lotus[i])
            # `rendered_depth=` implies the `* (depth > 0)` of upstream's `depth_masks`.
            valid = prior_domain(prior, target, rendered_depth=depth, mask=masks[i])
            view, stats = normal_prior.depth_normal_prior_loss(depth, K, target, valid)
            total = total + view / B
            ctx.stats(self.name, stats, "np_depth_")
            ctx.stat(f"ds/{self.name}/target_is_lotus", source == "lotus")
        return self.cfg.w * total, {}
