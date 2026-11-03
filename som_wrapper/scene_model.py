# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""`ShellSceneModel`: upstream `SceneModel` plus the render backend, the raw and cull views and
loading of checkpoints with the extra parameters and buffers."""

from contextlib import contextmanager

import roma
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from flow3d.scene_model import SceneModel

from som_wrapper.gaussians import ShellGaussianParams

TRACK_KWARGS = ("target_ts", "target_w2cs", "target_means")
AUX_KEYS = ("normal", "depth_valid")


def _hit(mask):
    return mask is not None and bool(mask.any())


class ShellSceneModel(SceneModel):
    """Upstream `SceneModel` plus the backend dispatch point, model views and checkpoint loading.

    Every attribute below is a class default, so a model nobody configured renders,
    saves and loads exactly like upstream's.
    """

    backend = None  # callable with gsplat's `rasterization` contract; may add AUX_KEYS to info
    capture = None  # list that collects every render's out_dict
    drop_tracks = False
    _in_step = False
    _pose_calls = 2  # zeroed just before upstream's forward: a pre_step pose is never call 1 or 2
    _cull = (None, None)

    @classmethod
    def bind(cls, modules):
        stateful = [m for m in modules if m.extra_state()]
        if not stateful:
            return cls

        def get_extra_state(self):
            return {m.name: m.extra_state() for m in stateful}

        def set_extra_state(self, state):
            for m in stateful:
                if m.name in state:
                    m.load_extra_state(state[m.name])

        return type(
            cls.__name__,
            (cls,),
            {"get_extra_state": get_extra_state, "set_extra_state": set_extra_state},
        )

    @classmethod
    def from_state_dict(cls, sd):
        """Upstream `init_from_state_dict` plus the extra `*.params.*` keys and row/frame buffers.

        Like upstream, `{fg,bg}.scene_center/scene_scale` are looked up under `params.` and
        never found, so `bg_scene_scale` stays 1.0 (the cull threshold depends on it).
        A checkpoint's `_normal_frame` buffer, if present, must name each gaussian's own frame (0); it is then
        dropped.
        """
        sd = dict(sd)
        extra = sd.pop("_extra_state", None)
        model = SceneModel.init_from_state_dict(sd)
        model.__class__ = cls
        for part in ("fg", "bg"):
            gp = getattr(model, part)
            if gp is None:
                continue
            gp.__class__ = ShellGaussianParams
            pre = f"{part}.params."
            for k, v in sd.items():
                name = k[len(pre) :]
                if not k.startswith(pre) or name in gp.params:
                    continue
                gp.params[name] = nn.Parameter(v)
            if sd.get(f"{part}._mip_filter") is not None:
                gp.set_mip_filter(sd[f"{part}._mip_filter"])
            if f"{part}._normal_frame" in sd and int(sd[f"{part}._normal_frame"]) != 0:
                raise ValueError("this checkpoint stores its normals in the canonical frame "
                                 "(--geometry.normal-field.frame canonical), which no longer exists")
        if extra is not None and cls.get_extra_state is not nn.Module.get_extra_state:
            model.set_extra_state(extra)
        return model

    def parts(self):
        return [p for p in (self.fg, self.bg) if p is not None]

    @property
    def has_normals(self):
        return all(p.has_normals for p in self.parts())

    @property
    def in_raw_view(self):
        return self.fg._raw

    @contextmanager
    def raw_view(self):
        """Unfiltered `get_scales`/`get_opacities`: the parameters adaptive control decides on."""
        prev = self.fg._raw
        for p in self.parts():
            p._raw = True
        try:
            yield self
        finally:
            for p in self.parts():
                p._raw = prev

    @contextmanager
    def cull_view(self, force=None, protect=None):
        """(G,) masks seen by upstream cull: force -> opacity 0; protect -> opacity 1, scale 0."""
        self._cull = (force, protect)
        try:
            yield self
        finally:
            self._cull = (None, None)

    def get_opacities_all(self):
        o = super().get_opacities_all()
        force, protect = self._cull
        if _hit(force):
            o = o.masked_fill(force, 0.0)
        if _hit(protect):
            o = o.masked_fill(protect, 1.0)
        return o

    def get_scales_all(self):
        s = super().get_scales_all()
        protect = self._cull[1]
        return s.masked_fill(protect[:, None], 0.0) if _hit(protect) else s

    @property
    def has_mip_filter(self):
        return self.fg.has_mip_filter

    def set_mip_filter(self, filter_3d):
        """(G, 1) filter over fg then bg, or None to clear it."""
        n_fg = self.num_fg_gaussians
        self.fg.set_mip_filter(None if filter_3d is None else filter_3d[:n_fg])
        if self.bg is not None:
            self.bg.set_mip_filter(None if filter_3d is None else filter_3d[n_fg:])

    def get_normals_local_all(self):
        """(G, 3) each gaussian's normal in its own frame."""
        normals = self.fg.get_normals()
        if self.bg is not None:
            normals = torch.cat([normals, self.bg.get_normals()], dim=0)
        return normals

    def get_normals_all(self, quats, w2c=None):
        """(G, 4) posed quats -> (G, 3) oriented normals in world space, or view space given `w2c`."""
        normals = self.get_normals_local_all()
        if quats.shape[0] != normals.shape[0]:
            raise ValueError(f"expected {normals.shape[0]} posed quats, got {quats.shape[0]}")
        rotmats = roma.unitquat_to_rotmat(roma.quat_wxyz_to_xyzw(quats))
        normals = torch.einsum("gij,gj->gi", rotmats, normals)
        if w2c is not None:
            normals = torch.einsum("ij,gj->gi", w2c[:3, :3], normals)
        return normals.contiguous()

    @contextmanager
    def keep_tracks(self):
        """Real poses for a step hook: with `drop_tracks` set, a step's second pose call is the
        zero placeholder below."""
        drop, self.drop_tracks = self.drop_tracks, False
        try:
            yield self
        finally:
            self.drop_tracks = drop

    def compute_poses_all(self, ts):
        self._pose_calls += 1
        if not (self._in_step and self._pose_calls <= 2):
            return super().compute_poses_all(ts)
        # recomputed in backward after every render's backward, i.e. off the peak
        if self._pose_calls == 1:
            return checkpoint(SceneModel.compute_poses_all, self, ts, use_reentrant=False)
        # upstream trainer.py:256 binds the target quats to `_` and never reads them
        z = self.fg.params["means"].new_zeros(())
        means = (z.expand(self.num_gaussians, len(ts), 3) if self.drop_tracks
                 else checkpoint(SceneModel.compute_poses_all, self, ts, use_reentrant=False)[0])
        return means, z.expand(self.num_gaussians, len(ts), 4)

    def _rasterize(self, **kw):
        out = self.backend(**kw) if self.backend is not None else super()._rasterize(**kw)
        self._aux = {k: out[2][k] for k in AUX_KEYS if k in out[2]}
        return out

    def render(self, *args, **kw):
        # A flag leaked past a training step would reach the validator, which reads tracks_3d.
        assert not self.drop_tracks or self._in_step, "drop_tracks is set outside a training step"
        if self.drop_tracks:
            for k in TRACK_KWARGS:
                kw.pop(k, None)
        self._aux = {}
        out = super().render(*args, **kw)
        out.update(self._aux)
        self._aux = {}
        if self.capture is not None:
            self.capture.append(out)
        return out
