# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Their `params` / `variables` / Adam seen as our scene and its parts (`dynamic_shells/plugin/contract.py`), for
both stages' trainer façades (`track.TrackHost`, `refine.RefineHost`).

The one file that knows both their params layout and our interface. Their dict holds every gaussian,
and fg is `seg_colors[:, 0] > 0.5`, their own test (train.py:108). Two storage layouts:
- **theirs** (the tracker through their density control): fg and bg interleaved, since their split draws
  `torch.normal` in row order. The scene's (G,) reads gather fg first, and parts are read-only.
- **fg first** (`partitioned`: the refine from its load, the tracker once modules join, at
  `TrackHost.start_modules`): parts are row slices, written in place, as modules need. Our parameters
  (`normals`, `occupancy`) are staged per part by module `alloc`s, then committed into their dict, each
  with its own Adam group (`commit`), so their `remove_points` carries them; the render hook (`render`)
  puts our activations through our renderer.
"""

from collections.abc import MutableMapping
from contextlib import contextmanager
from types import MappingProxyType

import roma
import torch
import torch.nn.functional as F
from loguru import logger as guru

from d3dgs_wrapper import upstream
from dynamic_shells.losses.geometry.normal_field import decode_normals
from dynamic_shells.rendering import ours
from dynamic_shells.rendering.mip import mip_apply

#: Our names for their per-gaussian keys (train.py:55-64); `cam_m` / `cam_c` are per camera.
KEYS = {"means": "means3D", "quats": "unnorm_rotations", "scales": "log_scales",
        "opacities": "logit_opacities", "colors": "rgb_colors"}
PER_CAMERA = ("cam_m", "cam_c")
#: The keys their output keeps per frame (helpers.py:98-104, stacked at :109-113); the rest is frame 0's.
FRAME_KEYS = ("means3D", "unnorm_rotations", "rgb_colors")
#: Their cameras' near plane (`get_dataset`: `setup_camera(..., near=1.0, far=100)`).
NEAR = 1.0
#: Where both gaussian kernels cull (view z <= 0.2, theirs and `ours`): nothing nearer is ever rendered, so the
#: mesh is culled there too (`raster.render`'s `near`). Panoptic's cameras sit in the dome among gaussians of
#: their own housings, which only this hides.
MESH_NEAR = 0.2
NOT_YET = "the tracker partitions only once their density control is over"
#: Modules that change what their rasterizer is given (the scale floor, the mip filter) or replace it: any of
#: them installs the scene's render hook (seam 2).
HOOKED = ("core.robust", "rendering.mip", "rendering.ours")


def module_lrs(active) -> dict:
    """Our parameters' lrs: each module's fg value (`Module.lrs`). D3DGS holds one group per key, so a
    different bg value (milo's occupancy) collapses onto fg's, with a warning."""
    lrs = [(*k.split("."), lr) for m in active for k, lr in m.lrs.items()]
    out = {name: lr for part, name, lr in lrs if part == "fg"}
    for name, lr in {(n, x) for part, n, x in lrs if part == "bg" and x != out.get(n, x)}:
        guru.warning(f"bg {name} lr {lr:g}: D3DGS trains it at its fg lr, {out[name]:g}")
    return out


class PartParams(MutableMapping):
    """A part's rows of their per-gaussian keys, under their names and ours (`KEYS`), at the canonical
    frame: views into fg-first storage, so writes reach their params. A key set before
    `Scene.commit` is staged: one of our parameters, which a module `alloc` makes per part."""

    def __init__(self, part):
        self.part = part

    def __getitem__(self, k):
        s, fg = self.part.scene, self.part.fg
        if k in s.staged and fg in s.staged[k]:
            return s.staged[k][fg]
        key = s.key(KEYS.get(k, k))
        if key in PER_CAMERA or key not in s.params:
            raise KeyError(k)
        return s.params[key][self.part.rows]

    def __setitem__(self, k, v):
        self.part.scene.stage(k, self.part.fg, v)

    def __delitem__(self, k):
        raise TypeError("their rows leave only through `Scene.remove`")

    def __iter__(self):
        s, fg = self.part.scene, self.part.fg
        shared = [k for k in s.params if k not in PER_CAMERA and "@" not in k]  # theirs and ours
        return iter(dict.fromkeys([*FRAME_KEYS, *shared, *KEYS, *(k for k, v in s.staged.items() if fg in v)]))

    def __len__(self):
        return sum(1 for _ in self)


class Part:
    """The fg or bg rows of the scene: row slices once storage is fg first, gathered and read-only
    otherwise. `row_buffers` (the mip filter's, `add_row_buffer`'s) follow every row edit."""

    min_scale = 0.0  # written by core.robust

    def __init__(self, scene, fg: bool):
        self.scene, self.fg = scene, fg
        self.row_buffers, self.persistent = (), ()

    @property
    def rows(self):
        s = self.scene
        if s.partitioned:
            n = s.num_fg_gaussians
            return slice(0, n) if self.fg else slice(n, s.num_gaussians)
        is_fg = s.is_fg
        return torch.nonzero(is_fg if self.fg else ~is_fg)[:, 0]

    @property
    def params(self):
        """`PartParams` on fg-first storage; else a read-only snapshot of their keys at these rows."""
        if self.scene.partitioned:
            return PartParams(self)
        r = self.rows
        out = {k: v[r] for k, v in self.scene.params.items() if k not in PER_CAMERA}
        return MappingProxyType(out | {ours: out[theirs] for ours, theirs in KEYS.items()})

    @property
    def num_gaussians(self) -> int:
        r = self.rows
        return r.stop - r.start if isinstance(r, slice) else len(r)

    def _activations(self):
        """(N, 3) scales floored at `min_scale` and (N,) opacities, mip-filtered outside the raw view."""
        p, r = self.scene.params, self.rows
        s, o = torch.exp(p["log_scales"][r]), torch.sigmoid(p["logit_opacities"][r])[:, 0]
        s = s.clamp_min(self.min_scale) if self.min_scale else s
        return mip_apply(s, o, None if self.scene.in_raw_view else self.mip_filter)

    def get_scales(self):
        return self._activations()[0]

    def get_opacities(self):
        return self._activations()[1]

    def get_quats(self):
        """(N, 4) canonical (frame-0) unit quats, wxyz."""
        q, n = self.scene.compute_poses_all(None)[1][:, 0], self.scene.num_fg_gaussians
        return q[:n] if self.fg else q[n:]

    def get_normals(self):
        return decode_normals(self)

    @property
    def has_normals(self) -> bool:
        return "normals" in self.params

    @property
    def mip_filter(self):
        return getattr(self, "_mip_filter", None)

    @property
    def has_mip_filter(self) -> bool:
        return self.mip_filter is not None

    def set_mip_filter(self, filter_3d):
        self.add_row_buffer("_mip_filter", None if filter_3d is None else filter_3d.reshape(-1, 1))

    def add_row_buffer(self, name, t=None, persistent=True):
        self.scene.require_partitioned("row buffers")
        if t is not None and t.shape[0] != self.num_gaussians:
            raise ValueError(f"row buffer {name!r} has {t.shape[0]} rows for {self.num_gaussians} gaussians")
        setattr(self, name, t)
        self.row_buffers = tuple(dict.fromkeys([*self.row_buffers, name]))
        if persistent:
            self.persistent = tuple(dict.fromkeys([*self.persistent, name]))


class Scene:
    """Their params as our scene (`ctx.model`), posed as the tracker holds them: `live` is the frame
    being tracked, `frames` the finished frames' outputs (their `params2cpu` dicts), which past poses
    read. `T` (their `train` module) serves the render hook, on fg-first storage only."""

    backend = None  # rendering.ours, set by its `alloc`
    has_bg = True
    capture = None  # an open step's `ctx.rendered`, which `render` appends to
    mesh_near = MESH_NEAR

    def __init__(self, params, variables, num_frames: int, T=None, partitioned: bool = False):
        self.params, self.variables, self.num_frames, self.T = params, variables, num_frames, T
        self.partitioned = partitioned  # rows are fg first (`partition`)
        self.fg, self.bg = Part(self, True), Part(self, False)
        self.live, self.frames = 0, []
        self.staged: dict[str, dict[bool, torch.Tensor]] = {}
        self.in_raw_view = False
        self._num_fg = None

    def require_partitioned(self, what: str):
        if not self.partitioned:
            raise NotImplementedError(f"{what}: fg-first storage only, which the tracker has not ({NOT_YET})")

    def key(self, name: str) -> str:
        """Their key of per-gaussian key `name` at the canonical frame."""
        return name

    @property
    def is_fg(self) -> torch.Tensor:
        return self.params["seg_colors"][:, 0] > 0.5

    @property
    def order(self):
        """Their row of each of our rows: fg, then bg, each in storage order (every row, once partitioned)."""
        return slice(None) if self.partitioned else torch.cat([self.fg.rows, self.bg.rows])

    @property
    def num_gaussians(self) -> int:
        return self.params["seg_colors"].shape[0]

    @property
    def num_fg_gaussians(self) -> int:
        seg = self.params["seg_colors"]
        if not self.partitioned:
            return int((seg[:, 0] > 0.5).sum())
        if self._num_fg is None or self._num_fg[0] is not seg:  # their row edits replace the tensor
            self._num_fg = (seg, int((seg[:, 0] > 0.5).sum()))
        return self._num_fg[1]

    def parts(self):
        return [self.fg, self.bg]

    def compute_poses_all(self, ts):
        """(G, B, 3) means and (G, B, 4) unit quats at frames `ts`; None is frame 0."""
        poses = [self._pose(0)] if ts is None else [self._pose(int(t)) for t in ts.tolist()]
        return torch.stack([p[0] for p in poses], 1), torch.stack([p[1] for p in poses], 1)

    def _pose(self, t):
        """The live frame carries grad, a finished one is a detached copy of its output, a later one
        raises."""
        p, o = self.params, self.order
        if t == self.live:
            return p["means3D"][o], F.normalize(p["unnorm_rotations"][o])
        if t > self.live:
            raise ValueError(f"frame {t} is not tracked yet (live: {self.live})")
        f, dev = self.frames[t], p["means3D"].device
        return (torch.as_tensor(f["means3D"], device=dev)[o],
                F.normalize(torch.as_tensor(f["unnorm_rotations"], device=dev)[o]))

    def get_scales_all(self):
        return torch.cat([q.get_scales() for q in self.parts()])

    def get_opacities_all(self):
        return torch.cat([q.get_opacities() for q in self.parts()])

    def get_colors_all(self):
        """(G, 3) frame-0 colours, like the poses at None."""
        c = self.params["rgb_colors"] if self.live == 0 else torch.as_tensor(
            self.frames[0]["rgb_colors"], device=self.params["rgb_colors"].device)
        return c[self.order]

    @property
    def has_normals(self) -> bool:
        return all(q.has_normals for q in self.parts())

    def get_normals_local_all(self):
        """(G, 3) each gaussian's normal in its own frame."""
        return torch.cat([q.get_normals() for q in self.parts()])

    def get_normals_all(self, quats, w2c=None):
        """(G, 4) posed quats -> (G, 3) oriented normals in world space, or view space given `w2c`."""
        normals = self.get_normals_local_all()
        normals = torch.einsum("gij,gj->gi", roma.unitquat_to_rotmat(roma.quat_wxyz_to_xyzw(quats)), normals)
        if w2c is not None:
            normals = torch.einsum("ij,gj->gi", w2c[:3, :3], normals)
        return normals.contiguous()

    @property
    def has_mip_filter(self) -> bool:
        return self.fg.has_mip_filter

    def set_mip_filter(self, filter_3d):
        """(G, 1) filter over fg then bg, or None to clear it."""
        n = self.num_fg_gaussians
        self.fg.set_mip_filter(None if filter_3d is None else filter_3d[:n])
        self.bg.set_mip_filter(None if filter_3d is None else filter_3d[n:])

    @contextmanager
    def raw_view(self):
        """Unfiltered activations, which density control decides on."""
        prev, self.in_raw_view = self.in_raw_view, True
        try:
            yield self
        finally:
            self.in_raw_view = prev

    @contextmanager
    def keep_tracks(self):
        yield self  # poses are always real here

    def partition(self, optimizer, variables):
        """Rows fg first (a stable sort), in place: every per-gaussian key of theirs with its Adam moments, and
        their per-row variables. From here parts are row slices and modules can run."""
        n, perm = self.num_gaussians, torch.argsort((~self.is_fg).to(torch.uint8), stable=True)
        for g in optimizer.param_groups:
            if g["name"] in PER_CAMERA:
                continue
            old = g["params"][0]
            state = optimizer.state.pop(old, None)
            new = g["params"][0] = self.params[g["name"]] = torch.nn.Parameter(old.detach()[perm].contiguous())
            if state is not None:
                for k in ("exp_avg", "exp_avg_sq"):
                    if k in state and state[k].shape[:1] == (n,):
                        state[k] = state[k][perm].contiguous()
                optimizer.state[new] = state
        for k, v in list(variables.items()):
            if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == n:
                variables[k] = v.detach()[perm]
        self.partitioned, self._num_fg = True, None

    def stage(self, key: str, fg: bool, value):
        """Our parameter `key` for one part, allocated by a module before `commit`."""
        self.require_partitioned(f"our parameter {key!r}")
        if key in self.params:
            raise ValueError(f"{key!r} is already one of their params, so it cannot be re-allocated (a "
                             "width change, such as another --milo.n-pivots, needs a fresh run)")
        self.staged.setdefault(key, {})[fg] = value.detach()

    def commit(self, optimizer, lrs: dict):
        """Each staged key into their dict, fg rows then bg as one Parameter, with its own named Adam
        group at `lrs[key]`: their `cat_params_to_optimizer` / `remove_points` iterate every key, so
        ours follow their row edits."""
        for key, part in self.staged.items():
            if set(part) != {True, False}:
                raise RuntimeError(f"{key!r} was allocated for the {'fg' if True in part else 'bg'} part only")
            if key not in lrs:
                raise KeyError(f"no learning rate for {key!r}: its module declares none in `lrs`")
            p = self.params[key] = torch.nn.Parameter(torch.cat([part[True], part[False]]).contiguous())
            optimizer.add_param_group({"params": [p], "name": key, "lr": lrs[key]})
        self.staged = {}

    def remove(self, mask, variables, optimizer):
        """Drop the rows `mask` (G,), fg then bg: their `remove_points` edits every key of theirs and
        ours with its Adam moments, and the row buffers follow."""
        self.require_partitioned("removing rows")
        n = self.num_fg_gaussians
        for q, keep in ((self.fg, ~mask[:n]), (self.bg, ~mask[n:])):
            for name in q.row_buffers:
                if (b := getattr(q, name)) is not None:
                    setattr(q, name, b[keep])
        upstream.external().remove_points(mask, self.params, variables, optimizer)

    def state(self) -> dict:
        """What a checkpoint needs beyond their params and Adam: the row buffers."""
        return {"buffers": {q.fg: {n: getattr(q, n) for n in q.persistent} for q in self.parts()}}

    def load_state(self, state: dict):
        if state.get("normal_frame", "local") != "local":  # normals are stored in the local frame only
            raise ValueError(f"this checkpoint stores its normals in the {state['normal_frame']!r} frame "
                             "(--geometry.normal-field.frame), which no longer exists")
        for q in self.parts():
            for name, b in state["buffers"][q.fg].items():
                q.add_row_buffer(name, b)

    def render(self, rendervar, data, mode: str):
        """Their `RENDER_HOOK` (seam 2): `rendervar` with our activations (floored, mip-filtered),
        through `ours.rasterize` when rendering.ours is on (their near plane and black background),
        else their rasterizer. Returns their `(image, radii, depth)`. The RGB pass of an open step
        lands in `capture` as our modules read a render; `means2D` is not connected (no densify)."""
        self.require_partitioned("the render hook")
        scales, opacities = self.get_scales_all(), self.get_opacities_all()[:, None]
        cam = data["cam"]
        if self.backend is None:
            return self.T.Renderer(raster_settings=cam)(**{**rendervar, "scales": scales, "opacities": opacities})
        f32 = dict(device=scales.device, dtype=torch.float32)
        call = ours.recomputed if ours.low_memory(self) else (lambda f, *a, **k: f(*a, **k))
        out = call(ours.rasterize, rendervar["means3D"], rendervar["rotations"], scales, opacities,
                   rendervar["colors_precomp"], torch.tensor(data["w2c"], **f32),
                   torch.tensor(data["k"], **f32), (cam.image_width, cam.image_height),
                   scales.new_zeros(3), **ours.knobs(self), require_depth=mode == "rgb", znear=NEAR)
        if mode == "rgb" and self.capture is not None:
            self.capture.append({"img": out["img"][None], "depth": out["depth"][None],
                                 "normal": out["normal"][None], "depth_valid": (out["depth"] > 0)[None],
                                 "acc": out["alpha"][None]})
        return out["img"].permute(2, 0, 1), out["radii"], out["depth"].permute(2, 0, 1)


class FrameScene(Scene):
    """The refine's scene: every frame's means, rotations and colours as keys of their dict
    (`means3D@<t>`, `unnorm_rotations@<t>`, `rgb_colors@<t>`), storage fg first. Every frame carries
    grad on its own steps. Frame 0 is the canonical, which the canonical terms read at every step while
    its images reach it on one step in T: so the canonical (`compute_poses_all(None)`) is a detached
    reference except on a step that draws frame 0 (`canonical_live`, set by `RefineHost.step`), and
    frame 0 trains like every frame. The tracker's frame 0 stays as row buffers
    (`keep_reference`), which their graph is built from."""

    canonical_live = True  # the step draws frame 0; outside a step, live

    def __init__(self, T, params, variables, num_frames: int):
        super().__init__(params, variables, num_frames, T=T, partitioned=True)

    def key(self, name):
        return f"{name}@0" if name in FRAME_KEYS else name

    def _pose(self, t):
        return self.params[f"means3D@{t}"], F.normalize(self.params[f"unnorm_rotations@{t}"])

    def compute_poses_all(self, ts):
        if ts is None and not self.canonical_live:
            means, quats = self._pose(0)
            return means.detach()[:, None], quats.detach()[:, None]
        return super().compute_poses_all(ts)

    def keep_reference(self):
        """Frame 0 as loaded (the tracker's), detached, as row buffers `ref_means` / `ref_quats`, which row
        edits cut and checkpoints keep."""
        n = self.num_fg_gaussians
        for name, key in (("ref_means", "means3D@0"), ("ref_quats", "unnorm_rotations@0")):
            v = self.params[key].detach().clone()
            self.fg.add_row_buffer(name, v[:n])
            self.bg.add_row_buffer(name, v[n:])

    def reference(self) -> dict:
        """The tracker's frame 0 (`keep_reference`) as their params dict."""
        cat = lambda name: torch.cat([getattr(q, name) for q in self.parts()])  # noqa: E731
        return {"seg_colors": self.params["seg_colors"], "means3D": cat("ref_means"),
                "unnorm_rotations": cat("ref_quats")}

    def get_colors_all(self):
        return self.params["rgb_colors@0"]

    def frame(self, t: int) -> dict:
        """Their params dict at frame `t`: the shared keys and frame `t`'s, under their names."""
        return {**{k: v for k, v in self.params.items() if "@" not in k},
                **{k: self.params[f"{k}@{t}"] for k in FRAME_KEYS}}


def restore(optimizer, params: dict, saved: dict, state: dict):
    """A checkpoint's `saved` params into their dict and Adam, in place, which their functions expect:
    each key rebinds its named group (a key the optimizer lacks, ours, gets one), then Adam's
    moments, steps and lrs come from `state`."""
    groups = {g["name"]: g for g in optimizer.param_groups}
    for k, v in saved.items():
        p = params[k] = torch.nn.Parameter(v)
        if k in groups:
            groups[k]["params"][0] = p
        else:
            optimizer.add_param_group({"params": [p], "name": k, "lr": 0.0})
    optimizer.state.clear()
    optimizer.load_state_dict(state)
