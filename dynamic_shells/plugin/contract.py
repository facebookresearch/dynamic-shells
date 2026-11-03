# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""What module hooks read from a wrapper: the scene (`ctx.model`, `tr.model`), its parts, the trainer
(`tr` in `setup`, `ctx.tr`) and the batch.

A wrapper provides these to run our modules on its upstream: `som_wrapper` (`ShellGaussianParams`,
`ShellSceneModel`, `ShellsTrainer`) and `d3dgs_wrapper` (`scene.Part`, `scene.FrameScene` and the
trainer `refine.RefineHost`, the refine's; the tracker's `scene.Scene` and `track.TrackHost`, whose rows
stay interleaved, refusing what only modules reach, until modules join after frame 0's density control).
The protocols list members; the conventions below are part of the contract:

- **Rows are fg then bg.** Every (G,) tensor and mask indexes that concatenation, `G = num_gaussians`,
  and the first `num_fg_gaussians` rows are fg.
- **Row edits go through the driver.** Densify, cull and prune are the wrapper's; modules ask for them
  in `control(ctx, edits)` with (G,) masks (`edits.force`, `exclude`, `cull`, `protect`, `veto`) and
  `edits.limit` (the most rows a densification round may add), and every edit is followed by
  `after_control(ctx, ran=True)`. Row buffers (`add_row_buffer`) follow it.
- **Poses.** `compute_poses_all(ts)` is `(G, B, 3)` means and `(G, B, 4)` quats at the frames `ts`;
  `None` is the canonical frame. Quats are wxyz.
- **Activations.** `get_scales*` / `get_opacities*` are floored at the part's `min_scale` and
  mip-filtered, except inside `raw_view()`, which density control decides on.
- **Renders.** `ctx.rendered[i]` is batch item i's render dict; modules read `depth (1, H, W, 1)`,
  `normal (1, H, W, 3)` and `depth_valid`, which `rendering.ours` adds.

Optional trainer members, read with `getattr`: `shell_frozen` (default False: milo, the mip filter and
the pivot graph stop rebuilding, the camera cache stops observing, and milo writes `live.npz` once, at the
end, as trained; SoM's fit and the D3DGS refine set it from `--core.trainer.freeze-shell-after`), `shell_freeze_step`
(default None: the first frozen step, set beside `shell_frozen`; milo checkpoints the shell that will freeze once no
rebuild is left before it), `mip_frozen` (default `shell_frozen`: the mip filter stops refreshing; the fit hosts keep
it False), `cull_rows(mask)` (rows removed outside density control, then `after_control(ran=True)`:
`--particle-control.prune.after-densify` and the D3DGS refine's `--bg-cull-big`; a trainer without it is not pruned
that way; refused once `shell_frozen`: no row is removed after the freeze, so milo never rebuilds a frozen shell),
`rig()` (a multi-view trainer's every training view as `(t, camera, w2c, K)`, which the camera cache and the mip
filter read), `first_module_step` (default 0: where the mip
filter installs) and `mesh_start` (default 0: milo's earliest step), for a trainer that starts modules
late (the D3DGS tracker). Optional scene members: `mesh_near` (default
`milo.raster.NEAR_EPS`): the view z nearer than which its renders draw nothing, where mesh renders cull;
`bg_frame0` (default False) with `bg_rows` ((G,) bool): a post-hoc scene whose upstream holds its background static
but stores it per frame (D3DGS), whose meshes `core.poses.mesh_pose_at` poses with that background at frame 0.

The train cfg: a module's flags at `cfg.<group>.<leaf>`, which is all a `check(cfg)` may read besides
`getattr(cfg, "use_2dgs", False)` (SoM's) and `cfg.data` (SoM's dataset config, read with `getattr`);
hooks also read `tr.cfg.num_epochs` (milo's `after_save`, through `core.freeze.run_epochs`).
"""

from typing import Any, ContextManager, MutableMapping, Protocol, runtime_checkable

import torch
from torch import Tensor


@runtime_checkable
class Part(Protocol):
    """One row block of the scene: fg or bg."""

    params: MutableMapping[str, Tensor]  # raw: `means`, `scales` (shape, device); our `normals`, `occupancy`
    num_gaussians: int
    min_scale: float  # written by core.robust
    has_normals: bool
    has_mip_filter: bool
    mip_filter: Tensor | None  # (N, 1)

    def get_scales(self) -> Tensor: ...  # (N, 3)
    def get_opacities(self) -> Tensor: ...  # (N,)
    def get_quats(self) -> Tensor: ...  # (N, 4) wxyz, canonical
    def get_normals(self) -> Tensor: ...  # (N, 3) in each gaussian's own frame: normal_field.decode_normals
    def set_mip_filter(self, filter_3d: Tensor | None) -> None: ...
    def add_row_buffer(self, name: str, t: Tensor | None = None, persistent: bool = True) -> None: ...


@runtime_checkable
class Scene(Protocol):
    fg: Part
    bg: Part | None
    backend: object | None  # written by rendering.ours, read by `ours.knobs`
    num_gaussians: int
    num_fg_gaussians: int
    num_frames: int
    has_bg: bool
    has_normals: bool
    has_mip_filter: bool
    in_raw_view: bool

    def parts(self) -> list[Part]: ...  # [fg, bg], bg if present
    def compute_poses_all(self, ts: Tensor | None) -> tuple[Tensor, Tensor]: ...
    def get_scales_all(self) -> Tensor: ...  # (G, 3)
    def get_opacities_all(self) -> Tensor: ...  # (G,)
    def get_colors_all(self) -> Tensor: ...  # (G, 3)
    def get_normals_local_all(self) -> Tensor: ...  # (G, 3)
    def get_normals_all(self, quats: Tensor, w2c: Tensor | None = None) -> Tensor: ...  # posed (G, 4) quats -> (G, 3)
    # world, or view given w2c
    def set_mip_filter(self, filter_3d: Tensor | None) -> None: ...  # (G, 1), or None to clear
    def raw_view(self) -> ContextManager: ...
    def keep_tracks(self) -> ContextManager: ...  # real poses inside a step hook (SoM drops some)


@runtime_checkable
class Trainer(Protocol):
    model: Scene
    active: list  # module instances, in (stage, order)
    device: torch.device
    work_dir: str
    cfg: Any  # the run's config: a module's flags at `cfg.<group>.<leaf>`, and `num_epochs` (above)
    epoch: int
    optimizers: dict[str, torch.optim.Optimizer]  # core.robust hooks each one
    running_stats: dict[str, Tensor]  # (G,) `xys_grad_norm_acc`, `vis_count`, `max_radii`
    control_over: bool  # density control has run its last round


#: Batch keys every wrapper provides, B items: `imgs (B, H, W, 3)` in [0, 1], `ts (B,)` frame ids,
#: `w2cs (B, 4, 4)` OpenCV world-to-camera, `Ks (B, 3, 3)` pixel intrinsics, `masks (B, H, W)` fg.
#: Optional: `valid_masks (B, H, W)`; `cams (B,)` camera ids, multi-view only.
BATCH_KEYS = ("imgs", "ts", "w2cs", "Ks", "masks")
#: SoM's only. A module that needs one declares `upstreams = ("som",)`; one that can do without
#: reads it with `.get`.
SOM_BATCH_KEYS = ("depths", "normals", "query_tracks_2d", "target_ts", "target_w2cs", "target_Ks",
                  "target_tracks_2d", "target_visibles", "target_invisibles", "target_confidences",
                  "target_track_depths")
