# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The `--rendering.*` backends: flags (`Cfg`), `requires` and trainer hooks; the math of
`--rendering.<leaf>.*` is in `<leaf>.py`."""

from dataclasses import asdict, dataclass, replace

import torch
import torch.nn.functional as F
from gsplat.rendering import rasterization
from loguru import logger as guru

from dynamic_shells.rendering import mip, ours
from dynamic_shells.plugin.config import retire_state
from dynamic_shells.plugin.ctx import low_memory, trainer_member
from dynamic_shells.plugin.module import Module, register


@register
class Mip(Module):
    """3D mip filter

    Installed at step 0, refreshed after every control round and every `EVERY` steps, over the
    scene's cameras (SoM) or the trainer's rig (D3DGS).
    """

    name, order = "rendering.mip", 900
    EVERY = 100

    @dataclass
    class Cfg:
        on: bool = False

    img_wh = None

    def pre_step(self, ctx):
        # The trainer has no dataset; the batch frames are `get_img_wh()`'s size. Step 0
        # runs before any render, on the init params.
        if self.img_wh is not None:
            return
        self.img_wh = tuple(ctx.batch["imgs"].shape[2:0:-1])
        if ctx.model.has_mip_filter:
            return
        if ctx.step == trainer_member(ctx, "first_module_step", 0):  # the D3DGS tracker starts modules late
            self._set(ctx, "installed")
        else:
            guru.warning("--rendering.mip.on, but the resumed ckpt has no filter; not installing "
                         "one onto trained opacities")

    def after_control(self, ctx, ran):
        # One compute serves both triggers: it reads poses and cameras, never the current filter.
        every = self.EVERY
        # Frozen with the shell by default (the tracker keeps frame 0's filter); the fit hosts set `mip_frozen`
        # False, so it keeps refreshing through their frozen-shell phase.
        if trainer_member(ctx, "mip_frozen", trainer_member(ctx, "shell_frozen", False)):
            return
        if ctx.model.has_mip_filter and (ran or (every > 0 and ctx.step % every == 0)):
            self._set(ctx, "refreshed")

    def _set(self, ctx, what):
        m = ctx.model
        if hasattr(m, "Ks"):  # SoM: one camera per frame
            Ks, w2cs, ts = m.Ks, m.w2cs, None
        else:  # a multi-view rig: every training view of the trainer's `rig()`
            rig = ctx.tr.rig()
            ts = torch.tensor([t for t, *_ in rig])
            w2cs, Ks = torch.stack([v[2] for v in rig]), torch.stack([v[3] for v in rig])
        m.set_mip_filter(mip.compute(m, Ks, w2cs, time_ids=ts, img_wh=self.img_wh))
        guru.info(f"mip filter {what} at step {ctx.step}: fg median "
                  f"{float(m.fg.mip_filter.median()):.5f}")

    def load_extra_state(self, d):
        retire_state(self.name, d)  # a recorded `scale` / `every` must hold the fixed value (`RETIRED`), else refused


def gsplat_rgb(means, quats, scales, opacities, colors, backgrounds, viewmats, Ks, width, height):
    """gsplat's render of `colors`, the channels past the kernel's 3 (`Ours.__call__`)."""
    return rasterization(means=means, quats=quats, scales=scales, opacities=opacities, colors=colors,
                         backgrounds=backgrounds, viewmats=viewmats, Ks=Ks, width=width, height=height,
                         packed=False, render_mode="RGB")[0]


@register
class Ours(Module):
    """ours tau-isosurface backend"""

    name, order = "rendering.ours", 800

    @dataclass
    class Cfg:
        on: bool = False
        tau: float = ours.DEFAULT_TAU
        kernel_size: float = ours.DEFAULT_KERNEL_SIZE

    @classmethod
    def check(cls, cfg):
        # The `_rasterize` seam (`shape-of-motion-0002-hooks.patch`) sits only in upstream's non-2DGS
        # branch: the pair would silently train gsplat-2DGS. SoM's flag; other upstreams have no 2DGS mode.
        if getattr(cfg, "use_2dgs", False):
            raise ValueError("--rendering.ours.on cannot be combined with --use-2dgs")

    #: `--core.trainer.low-memory` (`setup`): every pass, the step's renders and the auxiliary ones, rebuilds its
    #: buffers in the backward instead of holding them (`ours.recomputed`).
    low_memory = False

    def alloc(self, model):
        ours.require_available()
        model.backend = self

    def setup(self, tr):
        self.low_memory = low_memory(tr)

    def extra_state(self):
        return {k: v for k, v in asdict(self.cfg).items() if k != "on"}

    def load_extra_state(self, d):
        self.cfg = replace(self.cfg, **retire_state(self.name, d))

    def __call__(self, means, quats, scales, opacities, colors, backgrounds, viewmats, Ks,
                 width, height, packed=False, render_mode="RGB"):
        """gsplat `rasterization` for render modes "RGB" / "RGB+ED" -> `(img, alphas, info)`.

        The kernel has 3 colour channels (`config.h:24`): RGB, depth, alpha, normal, radii and
        the densify gradient come from ours; the rest from one gsplat pass.
        """
        want_depth = render_mode == "RGB+ED"
        C, N, D = viewmats.shape[0], means.shape[0], colors.shape[-1]
        c = self.cfg
        # ONE leaf for all cameras: a stack of per-camera leaves would sit outside the graph.
        xys = torch.zeros(C, N, 3, dtype=means.dtype, device=means.device,
                          requires_grad=torch.is_grad_enabled())

        call = ours.recomputed if self.low_memory else (lambda f, *a, **k: f(*a, **k))

        n = min(3, D)  # channels [0, 3), zero-padded to the kernel's 3
        outs = [call(ours.rasterize, means, quats, scales, opacities, F.pad(colors[:, :n], (0, 3 - n)), viewmats[i],
                     Ks[i], (width, height), F.pad(backgrounds[i, :n], (0, 3 - n)).contiguous(), tau=c.tau,
                     kernel_size=c.kernel_size, require_depth=want_depth, xys=xys[i])
                for i in range(C)]
        main = {k: torch.stack([o[k] for o in outs]) for k in outs[0] if k != "means2d"}
        parts = [main["img"][..., :n]]
        if D > 3:
            parts.append(call(gsplat_rgb, means, quats, scales, opacities, colors[:, 3:], backgrounds[:, 3:],
                              viewmats, Ks, width, height))
        info = {"means2d": xys, "radii": main["radii"]}
        if want_depth:
            parts.append(main["depth"])
            info.update(normal=main["normal"], depth_valid=main["depth"] > 0)
        img = torch.cat(parts, -1)
        return img, main["alpha"], info
