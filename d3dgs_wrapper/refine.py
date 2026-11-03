# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The refine (stage `fit`): every frame of a tracker's `params.npz` fitted jointly, our SoM training loop
on their state. An epoch visits every frame once, in random order, and each step takes one random training
camera of its frame, as their tracker draws one view per step: their `get_loss` on
that frame's view of their dict, plus every active module, then one step of their Adam. Density control
only prunes, through their `remove_points`, in the first `--core.trainer.control-epochs`.

Their dict holds the shared keys (scales, opacities, seg colours, camera exposure) and, for every
frame t, `means3D@t`, `unnorm_rotations@t` and `rgb_colors@t`, storage fg first, all in one Adam at
their lrs: a frame that was not sampled has no gradient and keeps its moments, as their tracker's
past frames do. With every module off this is the stock refine, D3DGS refined jointly: their loss
alone.

Two deviations from their tracker, in the stock refine and ours alike, for one upstream property: its
colour reference `prev_col` aliases the colours it trains (train.py:156, a `.detach()` of the same
storage), so their soft colour consistency is identically zero, and its per-frame Adam reset spares the
colours, so hidden gaussians' colours keep drifting on stale momentum, out of [0, 1]. Every frame's
colours therefore start from frame 0's (`--colour-reset`), and frame t's reference is a copy of frame
t-1's colours, so the term acts as their README means it to. Without the reset, training the shared
shape exposes the drifted colours in held-out views.
"""

import json
import math
import os
import time
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass, fields, make_dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import tyro
from loguru import logger as guru
from torch.utils.tensorboard import SummaryWriter

from d3dgs_wrapper import upstream
from d3dgs_wrapper.data import Panoptic
from d3dgs_wrapper.scene import FRAME_KEYS, HOOKED, PER_CAMERA, FrameScene, module_lrs, restore
from dynamic_shells.core import checkpoint, fit, freeze
from dynamic_shells.plugin import config as plugin_config, hooks, module
from dynamic_shells.plugin.ctx import Ctx

UPSTREAM = "d3dgs.refine"
#: `--core.trainer.*` flags the refine accepts and ignores: it checkpoints by `--checkpoint-minutes`.
IGNORED = ("checkpoint_every",)
#: The shared keys, then each frame's `FRAME_KEYS`; their lrs come from their `initialize_optimizer`.
SHARED = ("seg_colors", "logit_opacities", "log_scales", "cam_m", "cam_c")
SHAPE = ("logit_opacities", "log_scales")  # at their frame-0 lrs; lr 0 with `--freeze-shape`
FROZEN = ("seg_colors", "cam_m", "cam_c")  # lr 0, as theirs after frame 0 (train.py:182-185)
DECAYED = ("means3D", "rgb_colors")  # lr decayed over the epochs (`decay_lrs`); their rotations keep a constant lr
#: Per-row fit-start max scale (metres), preserved through culls and checkpoints for the growth-only guard.
SCALE_GUARD_REF = "_fit_scale_guard_reference"
#: `--bg-growth-w`: the background rows' fit-start log-scales, and (bg,) 1.0 on the rows the loss watches (the unseen
#: ones); persistent row buffers, so they follow culls and checkpoints.
BG_GROWTH_REF = "_bg_growth_reference"
BG_GROWTH_ROWS = "_bg_growth_rows"
#: `--bg-growth-w`'s unseen rows: transmittance-prune peak below this over every training view of every frame.
BG_GROWTH_UNSEEN = 0.05


def dome_cull(means, scales, cam_centres, num_fg: int, big: float) -> torch.Tensor:
    """(G,) bool, `--bg-cull-big`: background rows (index >= num_fg) whose largest scale exceeds `big` m and whose
    centre lies farther from the cameras' mean centre than the cameras' median distance to it (outside their dome)."""
    c0 = cam_centres.mean(0)
    radius = (cam_centres - c0).norm(dim=1).median()
    out = ((means - c0).norm(dim=1) > radius) & (scales.amax(1) > big)
    out[:num_fg] = False
    return out


def scale_growth_mask(log_scales: torch.Tensor, initial_max: torch.Tensor, threshold: float) -> torch.Tensor:
    """Rows that grew from at most ``threshold`` metres to above it during this joint fit.

    Rows already larger than the threshold at the fit start are kept: a tracker can legitimately carry a few very
    large background rows, while the guard targets rows the joint fit grows. Non-finite new scales are removed too.
    A non-positive threshold disables the guard.
    """
    if log_scales.ndim != 2 or log_scales.shape[1] != 3 or initial_max.shape != log_scales.shape[:1]:
        raise ValueError(f"scale guard expects (G, 3) log scales and (G,) reference, got "
                         f"{tuple(log_scales.shape)} and {tuple(initial_max.shape)}")
    if threshold <= 0:
        return torch.zeros(log_scales.shape[0], dtype=torch.bool, device=log_scales.device)
    current = torch.exp(log_scales).amax(dim=-1)
    return ((current > threshold) | ~torch.isfinite(current)) & (initial_max <= threshold)


@dataclass
class RefineConfig:
    """`work_dir` = RUN, written as `<root>/<exp>/<seq>/` in their layout: params.npz, plus cfg.yaml,
    checkpoints/ and meshes/ (milo's live.npz)."""

    work_dir: str
    data_dir: str  # the tracker's Panoptic scene
    params: str  # the tracker's params.npz, their `save_params` layout (stock D3DGS, or ours)
    num_epochs: int = 100  # an epoch visits every frame once, in random order, one random camera each
    num_frames: int = 0  # 0: every frame of the tracker's params.npz; N >= 2: the first N
    control_every: int = 500  # a control round every this many steps; fit-scale guard runs for the whole fit
    max_scale_growth: float = 5.0  # m; prune rows that cross this during the fit (0: off; initial large rows stay)
    checkpoint_minutes: float = 20.0  # a checkpoint at the first epoch end this long after the last (0: every epoch)
    image_only: bool = False  # their rgb + seg loss at every frame
    freeze_shape: bool = False  # the shared scales and opacities at lr 0
    # Background growth: > 0 = weight of a loss on the growth of the background rows that no training camera sees well
    # (transmittance-prune peak over every training view of every frame, at fit start, below `BG_GROWTH_UNSEEN`):
    # sum over those rows of relu(log max scale - log fit-start max scale - log k)^2, k = --bg-growth-k. It acts at
    # every step, the frozen-shell phase included; nothing is held or removed, and rows within k x their fit-start
    # size, the rows that shrink and every seen row are untouched. It keeps big background Gaussians that the
    # training cameras barely see from growing into a veil over held-out views.
    bg_growth_w: float = 0.0
    bg_growth_k: float = 1.5
    # Big background cull: > 0 = at a fresh fit start, once (long before the freeze), remove the background rows whose
    # largest rendered scale exceeds this many metres and whose frame-0 centre lies outside the training cameras' dome
    # (farther from their mean centre than their median distance to it): sheets of the dome wall that reach in front
    # of the cameras, which the fit turns into a veil over held-out views. Training cameras only.
    bg_cull_big: float = 0.0
    colour_reset: bool = True  # every frame's colours start from frame 0's: the tracker's colour drift dropped
    freeze_colours: bool = False  # colours fixed (after the reset: frame 0's at every frame)
    lr_decay: float = 0.01  # means (and trainable colours): lr decays log-linearly to this fraction
    batch_size: int | None = None  # views a step draws (None: 1): their loss averaged over them, modules see every render


def config_class(modules) -> type:
    """`RefineConfig` plus one group per module group (`--core.trainer.seed`, ...)."""
    return make_dataclass("D3DGSRefineConfig", plugin_config.groups(modules), bases=(RefineConfig,),
                          kw_only=True)


def build_config(args=None, modules=None):
    """Parse `args` (default `sys.argv`) and run every registry check for the refine; -> the cfg, with
    absolute paths (cfg.yaml records them)."""
    modules = module.discover() if modules is None else modules
    cfg = tyro.cli(config_class(modules), args=args)
    plugin_config.check_switches(cfg, modules, UPSTREAM)
    if cfg.batch_size is not None and cfg.batch_size < 1:
        raise ValueError(f"--batch-size {cfg.batch_size}: at least 1 view per step")
    if cfg.max_scale_growth < 0:
        raise ValueError(f"--max-scale-growth {cfg.max_scale_growth}: non-negative metres (0 disables it)")
    if cfg.bg_growth_w < 0:
        raise ValueError(f"--bg-growth-w {cfg.bg_growth_w}: non-negative")
    if cfg.bg_cull_big < 0:
        raise ValueError(f"--bg-cull-big {cfg.bg_cull_big}: metres, non-negative")
    if cfg.bg_growth_w > 0 and cfg.bg_growth_k < 1:
        raise ValueError(f"--bg-growth-k {cfg.bg_growth_k}: at least 1")
    trainer, default = cfg.core.trainer, type(cfg.core.trainer)()
    for f in fields(trainer):
        if f.name in IGNORED and getattr(trainer, f.name) != getattr(default, f.name):
            guru.warning(f"--core.trainer.{f.name.replace('_', '-')} has no effect on the D3DGS refine")
    return replace(cfg, **{k: str(Path(getattr(cfg, k)).absolute()) for k in ("work_dir", "data_dir", "params")})


def frames_of(params) -> int:
    """The frame count of a params.npz, off its `means3D` header (the array is ~1 GB)."""
    with zipfile.ZipFile(params) as z, z.open("means3D.npy") as f:
        version = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        return read(f)[0][0]


def load(T, data, cfg):
    """-> their (params, variables, optimizer) from the tracker's params.npz, and its other per-gaussian
    arrays (a tracker with our terms writes `normals`, `occupancy` and `mip_filter`): fg rows first, by a
    stable partition (each part keeps its order, so their kNN graph is the same), and Adam (their eps)
    at the lrs and scene radius of their own initialisers."""
    with np.load(cfg.params) as z:
        src = {k: z[k] for k in z.files}
    if src["means3D"].shape[0] < data.num_frames:
        raise ValueError(f"{cfg.params} has {src['means3D'].shape[0]} frames, the scene {data.num_frames}")
    perm = np.argsort(~(src["seg_colors"][:, 0] > 0.5), kind="stable")
    arrays = {k: src[k] if k in PER_CAMERA else src[k][perm] for k in SHARED}
    arrays |= {f"{k}@{t}": src[k][0 if k == "rgb_colors" and cfg.colour_reset else t][perm]
               for t in range(data.num_frames) for k in FRAME_KEYS}
    params = {k: torch.nn.Parameter(torch.tensor(v).cuda().float().contiguous()) for k, v in arrays.items()}
    init, init_vars = T.initialize_params(data.seq, data.meta)  # train.py:49-73
    lrs = {g["name"]: g["lr"] for g in T.initialize_optimizer(init, init_vars).param_groups}
    del init

    def lr(key):
        k = key.partition("@")[0]
        if k in FROZEN or (k in SHAPE and cfg.freeze_shape) or (k == "rgb_colors" and cfg.freeze_colours):
            return 0.0
        return lrs[k]

    optimizer = torch.optim.Adam([{"params": [v], "name": k, "lr": lr(k)} for k, v in params.items()],
                                 lr=0.0, eps=1e-15)
    n = params["seg_colors"].shape[0]  # their accumulators: `get_loss` writes and `remove_points` cuts them
    variables = {"scene_radius": init_vars["scene_radius"],
                 **{k: torch.zeros(n, device=params["seg_colors"].device)
                    for k in ("max_2D_radius", "means2D_gradient_accum", "denom")}}
    rest = {k: torch.tensor(v[perm]).cuda().float().contiguous() if v.ndim and v.shape[0] == n else v
            for k, v in src.items() if k not in {*SHARED, *FRAME_KEYS}}
    return params, variables, optimizer, rest


class RefineHost:
    """The refine's trainer façade (`plugin/contract.py`'s `Trainer`, `ctx.tr`), host of the shared fit loop
    (`core/fit.py`), and run state: their Adam over the frame table, their kNN graph, the frame sampler, and
    `work_dir/checkpoints/last.ckpt`, from which a relaunch resumes at that epoch's first step."""

    ctx = None  # the step's context, from `forward` to `control`
    # The frozen-shell phase (`--core.trainer.freeze-shell-after`, `core/freeze.py`): `shell_frozen` from the
    # freeze step on; the mip filter keeps refreshing (`mip_frozen`: only the tracker's follows its shell).
    shell_frozen = mip_frozen = False

    def __init__(self, T, data, cfg, active):
        self.T, self.data, self.cfg, self.active = T, data, cfg, list(active)
        params, variables, self.optimizer, rest = load(T, data, cfg)
        self.base_lr = {g["name"]: g["lr"] for g in self.optimizer.param_groups
                        if g["name"].partition("@")[0] in DECAYED and g["lr"] > 0}
        self.model = FrameScene(T, params, variables, data.num_frames)
        self.optimizers = {"d3dgs": self.optimizer}
        self.device, self.work_dir = params["seg_colors"].device, cfg.work_dir
        self.rng = np.random.default_rng(cfg.core.trainer.seed)  # the (frame, camera) sampler
        self.epoch = self.global_step = 0
        self.scale_guard_pruned = 0
        # After the shell freezes no row is removed by any path. The growth guard then only logs
        # what it would cull (`events`, the distinct rows `flagged`); `rows` is the count held from the freeze on.
        self.frozen_guard = {"events": [], "flagged": None, "rows": None}
        self.saved_at = time.monotonic()
        rng = self.resume()  # before `alloc`: restored keys of ours are not re-allocated
        lrs = module_lrs(self.active)
        if rng is None:  # a fresh start: from the tracker's shell, if it carries one
            self.carry(rest, lrs)
            self.model.keep_reference()
            self.set_scale_guard_reference()
        elif cfg.max_scale_growth > 0 and any(not hasattr(q, SCALE_GUARD_REF) for q in self.model.parts()):
            raise ValueError("--max-scale-growth needs the fit-start scale reference, which this checkpoint lacks: "
                             "restart this fit from its tracker")
        if cfg.bg_growth_w > 0 and rng is not None and not hasattr(self.model.bg, BG_GROWTH_ROWS):
            raise ValueError("--bg-growth-w: this checkpoint holds no fit-start background rows; restart this fit "
                             "from its tracker")
        for m in self.active:
            m.alloc(self.model)
        self.model.commit(self.optimizer, lrs)
        for m in sorted(self.active, key=lambda m: m.service):  # services last
            m.setup(self)
        if "neighbor_indices" not in self.model.variables:
            self.graph()
        if cfg.bg_cull_big > 0 and rng is None:  # before the rows the growth loss selects; never after a resume
            self.cull_rows(self.dome_cull_mask(cfg.bg_cull_big))
        if cfg.bg_growth_w > 0 and rng is None:  # scored as the modules render it: after their setup
            self.set_bg_growth_reference()
        if rng is not None:
            checkpoint.set_rng_state(rng, sampler=self.rng)
        if cfg.particle_control.prune.mode != "off" and self.control_end == 0:
            guru.warning(f"--particle-control.prune.mode {cfg.particle_control.prune.mode} runs no prune round: the "
                         f"first --core.trainer.control-epochs ({cfg.core.trainer.control_epochs}, of "
                         f"{self.steps_per_epoch} steps each) hold no multiple of --control-every {cfg.control_every}")
        self.writer = SummaryWriter(cfg.work_dir)

    def carry(self, rest: dict, lrs: dict):
        """A fresh refine starts from the shell of a tracker with our terms, where an active module trains it:
        our keys (`normals`, `occupancy`) staged, so the modules' `alloc` keeps them and `commit` gives them
        their lrs, and its mip filter as the scene's until `rendering.mip` refreshes it. Anything else in its
        params.npz (all of it, on a stock refine) is dropped, with a warning."""
        s, n = self.model, self.model.num_fg_gaussians
        mip = any(m.name == "rendering.mip" for m in self.active)
        for k in [k for k in rest if k in lrs and torch.is_tensor(rest[k])]:
            s.stage(k, True, rest[k][:n])
            s.stage(k, False, rest[k][n:])
        if mip and torch.is_tensor(rest.get("mip_filter")):
            s.set_mip_filter(rest["mip_filter"])
        if dropped := sorted(k for k in rest if k not in s.staged and not (k == "mip_filter" and mip)):
            guru.warning(f"{self.cfg.params}: not refined, and not written back: {dropped}")

    @torch.no_grad()
    def set_scale_guard_reference(self):
        """Remember each tracker row's starting size; the persistent buffers follow culls and checkpoints."""
        if self.cfg.max_scale_growth <= 0:
            return
        initial = torch.exp(self.model.params["log_scales"]).amax(dim=-1).detach()
        n = self.model.num_fg_gaussians
        self.model.fg.add_row_buffer(SCALE_GUARD_REF, initial[:n].clone())
        self.model.bg.add_row_buffer(SCALE_GUARD_REF, initial[n:].clone())
        guru.info(f"big-gaussian growth guard: {self.cfg.max_scale_growth:g} m (existing larger tracker rows kept)")

    @torch.no_grad()
    def dome_cull_mask(self, big: float) -> torch.Tensor:
        """(G,) `--bg-cull-big`: the background rows bigger than `big` m (largest rendered scale) centred, at frame 0,
        outside the training cameras' dome; foreground rows never."""
        from dynamic_shells.core.poses import pose_at

        centres = torch.stack([-(w2c[:3, :3].T @ w2c[:3, 3]) for _, _, w2c, _ in self.data.rig([0])]).to(self.device)
        means, _ = pose_at(self.model, 0, self.device)
        mask = dome_cull(means.detach(), self.model.get_scales_all().detach(), centres, self.model.num_fg_gaussians, big)
        c0 = centres.mean(0)
        self.bg_cull_stats = {"big_m": big, "dome_radius_m": round(float((centres - c0).norm(dim=1).median()), 3),
                              "culled": int(mask.sum()),
                              "bg_rows": int(self.model.num_gaussians - self.model.num_fg_gaussians)}
        guru.info(f"--bg-cull-big {big:g}: {self.bg_cull_stats['culled']} background rows bigger than {big:g} m centred "
                  f"outside the training cameras' dome (radius {self.bg_cull_stats['dome_radius_m']} m) removed at the "
                  "fit start (before the freeze)")
        return mask

    @torch.no_grad()
    def set_bg_growth_reference(self):
        """`--bg-growth-w`: remember the background rows' fit-start log-scales, and which of them the loss watches:
        those whose peak contribution to any training pixel (`unseen_peaks`) is below `BG_GROWTH_UNSEEN`."""
        s, n, c = self.model, self.model.num_fg_gaussians, self.cfg
        peaks, views, seconds = self.unseen_peaks()
        bg = peaks[n:]
        rows = (bg < BG_GROWTH_UNSEEN).float()
        self.bg_growth_stats = {"threshold": BG_GROWTH_UNSEEN, "views": views, "seconds": round(seconds, 1),
                                "bg_peak_median": float(bg.median()), "bg_peak_zero_frac": float((bg <= 0).float().mean())}
        guru.info(f"--bg-growth-w {c.bg_growth_w:g}: {int(rows.sum())} of {rows.numel()} background rows "
                  f"({float(rows.mean()):.1%}) peak below {BG_GROWTH_UNSEEN:g} over {views} training views (bg peak "
                  f"median {self.bg_growth_stats['bg_peak_median']:.3g}, "
                  f"{self.bg_growth_stats['bg_peak_zero_frac']:.1%} at zero, {seconds:.0f} s): their growth past "
                  f"{c.bg_growth_k:g}x their fit-start size is penalised for the whole fit; nothing is held or removed")
        s.bg.add_row_buffer(BG_GROWTH_REF, s.params["log_scales"][n:].detach().clone())
        s.bg.add_row_buffer(BG_GROWTH_ROWS, rows)

    @torch.no_grad()
    def unseen_peaks(self) -> tuple[torch.Tensor, int, float]:
        """(G,) the transmittance prune's `peak` (max over pixels of `Gt_i * Tprev_i` at the tau crossing) over every
        training camera of every frame, the scene as it renders now (the tracker's, at a fresh start); the number
        of views and the seconds it took."""
        from dynamic_shells.particle_control import prune
        from dynamic_shells.rendering import ours

        assert not self.model.in_raw_view, "scored as rendered, mip filter applied"
        md, start = self.data.meta, time.perf_counter()
        views = [(t, w2c.to(self.device), K.to(self.device)) for t, _, w2c, K in self.rig()]
        peaks = prune.accumulate(self.model, views, (int(md["w"]), int(md["h"])), "peak",
                                 **ours.knobs(self.model, "kernel_size"))
        return peaks, len(views), time.perf_counter() - start

    def bg_growth_loss(self) -> torch.Tensor:
        """`--bg-growth-w`: w * sum over the watched background rows of relu(log max scale - log fit-start max
        scale - log k)^2. `bg_growth_rows` counts the rows past k (a tensor: read with the step's stats)."""
        s, n = self.model, self.model.num_fg_gaussians
        rows = getattr(s.bg, BG_GROWTH_ROWS) > 0
        now = s.params["log_scales"][n:][rows].amax(1)
        ref = getattr(s.bg, BG_GROWTH_REF)[rows].amax(1)
        excess = (now - ref - math.log(self.cfg.bg_growth_k)).clamp_min(0)
        self.bg_growth_rows = (excess > 0).sum()
        return self.cfg.bg_growth_w * excess.square().sum()

    @torch.no_grad()
    def bg_growth_summary(self) -> dict | None:
        """scale_guard.json's `bg_growth`: the watched rows, and how far the background has grown."""
        if self.cfg.bg_growth_w <= 0:
            return None
        n, s = self.model.num_fg_gaussians, self.model
        rows = getattr(s.bg, BG_GROWTH_ROWS) > 0
        growth = (s.params["log_scales"][n:].amax(1) - getattr(s.bg, BG_GROWTH_REF).amax(1)).exp()
        return {"w": self.cfg.bg_growth_w, "k": self.cfg.bg_growth_k, "rows": int(rows.sum()),
                "bg_rows": s.num_gaussians - n, "rows_over_k": int((growth[rows] > self.cfg.bg_growth_k).sum()),
                "max_growth_unseen": float(growth[rows].max()) if bool(rows.any()) else 0.0,
                "max_growth_seen": float(growth[~rows].max()) if bool((~rows).any()) else 0.0,
                **({"unseen": self.bg_growth_stats} if getattr(self, "bg_growth_stats", None) else {})}

    @torch.no_grad()
    def scale_guard(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The current growth-only cull mask and activated max scale per row."""
        current = torch.exp(self.model.params["log_scales"]).amax(dim=-1)
        if self.cfg.max_scale_growth <= 0:
            return torch.zeros_like(current, dtype=torch.bool), current
        ref = torch.cat([getattr(q, SCALE_GUARD_REF) for q in self.model.parts()])
        return scale_growth_mask(self.model.params["log_scales"], ref, self.cfg.max_scale_growth), current

    def record_scale_guard(self, mask, current, step: int, stats=None, where: str = "round") -> int:
        """Log and accumulate one guard cull before its rows are removed."""
        count = int(mask.sum())
        if not count:
            return 0
        nfg = self.model.num_fg_gaussians
        fg = int(mask[:nfg].sum())
        peak = float(current[mask].max())
        self.scale_guard_pruned += count
        if stats is not None:
            stats.stat("fit/scale_guard/pruned", count)
            stats.stat("fit/scale_guard/pruned_fg", fg)
            stats.stat("fit/scale_guard/max_scale_m", peak)
            stats.stat("fit/scale_guard/pruned_total", self.scale_guard_pruned)
        guru.info(f"big-gaussian growth guard {where} @ step {step}: pruned {count} rows ({fg} fg) over "
                  f"{self.cfg.max_scale_growth:g} m, max {peak:g} m; {self.scale_guard_pruned} total")
        return count

    @torch.no_grad()
    def final_scale_guard(self):
        """Catch growth after the last periodic round before the final checkpoint/output; after the freeze it only
        logs (no prune after the freeze)."""
        mask, current = self.scale_guard()
        if not bool(mask.any()):
            return
        if self.shell_frozen:
            self.record_frozen_guard(mask, current, self.global_step, where="final")
            return
        self.record_scale_guard(mask, current, self.global_step, where="final")
        self.model.remove(mask, self.model.variables, self.optimizer)
        self.graph()
        hooks.after_control(Ctx(self.global_step, model=self.model, tr=self), ran=True)

    @torch.no_grad()
    def record_frozen_guard(self, mask, current, step: int, stats=None, where: str = "round") -> int:
        """After the freeze: log what the growth guard would cull, and remove nothing. The rows are fixed from the
        freeze on, so `flagged` (G,) accumulates the distinct rows ever over the threshold."""
        count = int(mask.sum())
        if not count:
            return 0
        fg = self.frozen_guard
        fg["flagged"] = mask.clone() if fg["flagged"] is None else fg["flagged"] | mask
        distinct = int(fg["flagged"].sum())
        event = {"step": int(step), "where": where, "rows": count, "fg": int(mask[:self.model.num_fg_gaussians].sum()),
                 "max_scale_m": float(current[mask].max()), "distinct_rows_since_freeze": distinct}
        fg["events"].append(event)
        if stats is not None:
            stats.stat("fit/scale_guard/frozen_would_cull", count)
            stats.stat("fit/scale_guard/frozen_would_cull_max_scale_m", event["max_scale_m"])
            stats.stat("fit/scale_guard/frozen_flagged_distinct", distinct)
        guru.info(f"big-gaussian growth guard {where} @ step {step}: frozen shell, NOT pruned: {count} rows "
                  f"({event['fg']} fg) over {self.cfg.max_scale_growth:g} m, max {event['max_scale_m']:g} m; "
                  f"{distinct} distinct rows flagged since the freeze")
        return count

    def hold_frozen_rows(self, step: int):
        """From the first frozen round on the gaussian count must not change (no prune after the freeze)."""
        rows, n = self.frozen_guard["rows"], self.model.num_gaussians
        if rows is None:
            self.frozen_guard["rows"] = n
            guru.info(f"shell frozen: {n} gaussians from step {step} to the end (no row is removed after the freeze)")
        elif rows != n:
            raise RuntimeError(f"{n} gaussians at step {step}, {rows} when the shell froze: no row may change after "
                               "the freeze")

    @property
    def steps_per_epoch(self) -> int:
        return self.data.num_frames

    @property
    def control_end(self) -> int:
        """The step count of the last prune round: the last multiple of `--control-every` within the
        first `--core.trainer.control-epochs`; 0: none."""
        window = min(self.cfg.core.trainer.control_epochs, self.cfg.num_epochs) * self.steps_per_epoch
        every = self.cfg.control_every
        return window - window % every if every > 0 else 0

    @property
    def control_over(self) -> bool:
        return self.global_step >= self.control_end

    @property
    def running_stats(self):
        """Their accumulators, fg then bg as storage: all zero, since the refine never densifies."""
        v = self.model.variables
        return {"xys_grad_norm_acc": v["means2D_gradient_accum"], "vis_count": v["denom"],
                "max_radii": v["max_2D_radius"]}

    def rig(self):
        return self.data.rig(range(self.data.num_frames))

    def graph(self):
        """Their kNN graph over fg and the background anchors, from the tracker's frame 0 (`FrameScene.reference`,
        rows cut by prune rounds), never from the frame 0 being refined (their `initialize_post_first_timestep`,
        given no optimizer groups to freeze, so the shape trains): what their loss holds every t > 0 to."""
        v = self.model.variables
        self.T.initialize_post_first_timestep(self.model.reference(), v, SimpleNamespace(param_groups=[]))
        del v["prev_pts"], v["prev_rot"]  # their tracker's constant-velocity start, unused here

    def at(self, t: int):
        """Their `get_loss` inputs at frame `t`: its params dict, and the variables it reads: the graph,
        and frame t-1's refs, detached (as train.py:149-156, without the constant-velocity step and
        the Adam reset that `initialize_per_timestep` also does), the colours copied (module docstring)."""
        s, v = self.model, dict(self.model.variables)
        if t > 0 and not self.cfg.image_only:
            n, p = s.num_fg_gaussians, s.params
            rot = F.normalize(p[f"unnorm_rotations@{t - 1}"].detach())
            fg = p[f"means3D@{t - 1}"].detach()[:n]
            v.update(prev_inv_rot_fg=rot[:n] * rot.new_tensor([1.0, -1.0, -1.0, -1.0]),
                     prev_offset=fg[v["neighbor_indices"]] - fg[:, None],
                     prev_col=p[f"rgb_colors@{t - 1}"].detach().clone())
        return s.frame(t), v

    @contextmanager
    def step(self, entries):
        """The step's context on their dataset entries (one, or a list: one per view); the render hook captures into
        `ctx.rendered`, and the canonical (frame 0) carries grad only if the step draws it (`FrameScene`)."""
        entries = [entries] if isinstance(entries, dict) else entries
        self.model.canonical_live = any(int(e["t"]) == 0 for e in entries)
        try:
            with hooks.step(self.global_step, self.model, self, self.data.batch(entries) if self.active else None) as ctx:
                self.model.capture = ctx.rendered
                yield ctx
        finally:
            self.model.capture, self.model.canonical_live = None, True

    def losses(self, ctx, loss):
        """Their loss plus every step-stage module term, which read the step's render (one RGB render per
        view)."""
        if ctx.rendered:
            assert len(ctx.rendered) == len(ctx.batch["ts"]), "one RGB render per view"
            ctx.rendered_all = {k: torch.cat([r[k] for r in ctx.rendered]) for k in ctx.rendered[0]}
        loss = hooks.losses(ctx, loss)
        if not loss.isfinite():
            raise FloatingPointError(f"non-finite loss at step {self.global_step}")
        return loss

    # The shared loop's host (`fit.Host`).

    def begin_epoch(self):
        self.decay_lrs()

    def batches(self):
        """An epoch's steps, each a list of `--batch-size` views (t, their dataset entry): view b of the steps visits
        every frame once, in its own random order, each on one random training camera."""
        orders = [self.rng.permutation(self.data.num_frames).tolist() for _ in range(self.cfg.batch_size or 1)]
        for ts in zip(*orders):
            yield [(t, self.data.entry(t, int(self.rng.integers(self.data.num_cams(t))))) for t in ts]

    def forward(self, batch):
        freeze.update(self, self.cfg.num_epochs * self.steps_per_epoch)  # the frozen-shell phase, from its step on
        with self.step([curr for _, curr in batch]) as ctx:             # ◆ pre_step
            losses = []
            for t, curr in batch:
                params, variables = self.at(t)                          # frame t's view of their dict
                losses.append(self.T.get_loss(params, curr, variables, t == 0 or self.cfg.image_only)[0])
            loss = losses[0] if len(losses) == 1 else sum(losses) / len(losses)  # their loss, averaged over the views
            loss = self.losses(ctx, loss)                               # ◆ + the step-stage terms, on every view
            if self.cfg.bg_growth_w > 0:                                # + the unseen background's growth
                loss = loss + self.bg_growth_loss()
        self.ctx = ctx
        return loss

    @torch.no_grad()
    def optimize(self):
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

    def checkpoint(self):
        """None per step: `end_epoch` writes one every `--checkpoint-minutes`."""

    def finish(self):
        # A completed checkpoint resumes without a forward, where the freeze is set: set it here too, so the final
        # guard follows the frozen rule.
        freeze.update(self, self.cfg.num_epochs * self.steps_per_epoch)
        self.final_scale_guard()
        if self.shell_frozen:
            self.hold_frozen_rows(self.global_step)
        self.save()

    @torch.no_grad()
    def control(self):
        """After the step: each control round applies the fit-growth scale guard; during the configured early
        prune window it also applies module culls. Once the shell is frozen nothing is removed: the guard (and any
        module cull) only logs what it would cull. Then `after_control`, tfevents, and the step count."""
        ctx = self.ctx
        done, ran, n = hooks.control(ctx), False, self.global_step + 1
        due = self.cfg.control_every > 0 and n % self.cfg.control_every == 0
        if due:
            cull = None
            if n <= self.control_end:
                e = hooks.edits(done, "cull")
                if e.veto or any(x is not None for x in (e.force, e.exclude, e.protect)):
                    raise NotImplementedError("the D3DGS refine only culls (no densify veto, force, exclude or protect)")
                cull = e.cull
            guard, current = self.scale_guard()
            if self.shell_frozen:  # no prune after the freeze
                if bool(guard.any()):
                    self.record_frozen_guard(guard, current, n, done)
                if cull is not None and bool(cull.any()):
                    guru.warning(f"frozen shell @ step {n}: the prune window would cull {int(cull.sum())} rows; "
                                 "NOT pruned (no prune after the freeze)")
            else:
                if bool(guard.any()):
                    self.record_scale_guard(guard, current, n, done)
                    cull = guard if cull is None else cull | guard
                if cull is not None and bool(cull.any()):
                    self.model.remove(cull, self.model.variables, self.optimizer)
                    self.graph()
                    ran = True
        hooks.after_control(done, ran)
        if self.shell_frozen:
            self.hold_frozen_rows(n)
        stats = {**ctx.flush(), **done.flush()}
        if self.global_step % 100 == 0:
            for k, v in {"train/loss": float(ctx.loss), "train/num_gaussians": self.model.num_gaussians,
                         "train/epoch": self.epoch, **stats, **gpu_mem()}.items():
                self.writer.add_scalar(k, v, self.global_step)
        self.global_step, self.ctx = n, None

    @torch.no_grad()
    def cull_rows(self, mask):
        """Remove the (G,) rows `mask` outside the prune window (milo's small-cluster prune): a prune round's
        `remove` and graph, then `after_control(ran=True)`. Refused once the shell is frozen (no prune after the
        freeze)."""
        n = self.model.num_fg_gaussians
        if self.shell_frozen:
            guru.warning(f"frozen shell @ step {self.global_step}: {int(mask.sum())} rows ({int(mask[:n].sum())} fg) "
                         "NOT culled (no prune after the freeze)")
            return
        self.model.remove(mask, self.model.variables, self.optimizer)
        self.graph()
        guru.info(f"culled {int(mask.sum())} gaussians ({int(mask[:n].sum())} fg) outside the prune window at "
                  f"step {self.global_step}, {self.model.num_gaussians} left")
        hooks.after_control(Ctx(self.global_step, model=self.model, tr=self), ran=True)

    def decay_lrs(self):
        """The lr schedule (`get_expon_lr_func(lr, lr * --lr-decay, max_steps=epochs)(epoch + 1)`):
        log-linear over the epochs, so the last epoch runs at `--lr-decay` times their lr, and so do the extra
        epochs of `--core.trainer.frozen-scale`."""
        f = self.cfg.lr_decay ** (min(self.epoch + 1, self.cfg.num_epochs) / self.cfg.num_epochs)
        for g in self.optimizer.param_groups:
            if g["name"] in self.base_lr:
                g["lr"] = self.base_lr[g["name"]] * f

    def end_epoch(self):
        """A checkpoint when `--checkpoint-minutes` have passed since the last; the final one is `save`'s."""
        self.epoch += 1
        due = time.monotonic() - self.saved_at >= 60 * self.cfg.checkpoint_minutes
        if self.epoch < freeze.run_epochs(self.cfg) and due:
            self.save()

    def save(self):
        """The checkpoint a relaunch resumes from, then `after_save` (milo writes its live.npz there at
        the end, mid-run at the next step)."""
        s, path = self.model, Path(self.work_dir) / "checkpoints" / "last.ckpt"
        checkpoint.save_atomic(path, {
            "epoch": self.epoch, "step": self.global_step, "params": {k: v.detach() for k, v in s.params.items()},
            "optimizer": self.optimizer.state_dict(), "variables": dict(s.variables), "scene": s.state(),
            "scale_guard_pruned": self.scale_guard_pruned, "frozen_guard": self.frozen_guard_state(),
            "rng": checkpoint.rng_state(sampler=self.rng), "extra_state": hooks.extra_state(self.active)})
        self.saved_at = time.monotonic()
        self.writer.flush()
        self.record_mem()
        guru.info(f"checkpoint at epoch {self.epoch} (step {self.global_step}): {path}")
        hooks.after_save(self, self.global_step, path)

    def record_mem(self):
        """The fit's peak GPU memory into RUN/run.json (`gpu.fit`; the largest over the run's launches)."""
        if not (m := gpu_mem()):
            return
        f = Path(self.work_dir) / "run.json"
        try:
            j = json.loads(f.read_text()) if f.exists() else {}
        except ValueError:
            j = {}
        g = j.setdefault("gpu", {}).setdefault("fit", {})
        for k, v in m.items():
            g[k.split("/")[1]] = round(max(g.get(k.split("/")[1], 0.0), v), 3)
        g.update(device=torch.cuda.get_device_name(), batch_size=self.cfg.batch_size or 1)
        tmp = f.with_name(f".run.json.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(j, indent=1) + "\n")
        os.replace(tmp, f)

    def resume(self):
        """The last checkpoint's state, if any, into their dict, Adam and variables, the scene and the
        modules; -> its RNG states, restored once the modules are set up."""
        path = Path(self.work_dir) / "checkpoints" / "last.ckpt"
        if not path.exists():
            return None
        ck = torch.load(path, map_location=self.device, weights_only=False)
        restore(self.optimizer, self.model.params, ck["params"], ck["optimizer"])
        self.model.variables.clear()
        self.model.variables.update(ck["variables"])
        self.model.load_state(ck["scene"])
        hooks.load_extra_state(self.active, ck["extra_state"])
        self.epoch, self.global_step = ck["epoch"], ck["step"]
        self.scale_guard_pruned = int(ck.get("scale_guard_pruned", 0))
        if ck.get("frozen_guard") is not None:
            fg = dict(ck["frozen_guard"])
            fg["flagged"] = None if fg.get("flagged") is None else fg["flagged"].to(self.device)
            self.frozen_guard = {"events": list(fg.get("events", [])), "flagged": fg["flagged"], "rows": fg.get("rows")}
        guru.info(f"resuming {self.work_dir} at epoch {self.epoch} (step {self.global_step})")
        return ck["rng"]

    def frozen_guard_state(self) -> dict:
        """`frozen_guard` for the checkpoint (the flagged mask on the CPU)."""
        fg = self.frozen_guard
        return {"events": list(fg["events"]), "rows": fg["rows"],
                "flagged": None if fg["flagged"] is None else fg["flagged"].detach().cpu()}

    def frozen_guard_summary(self, current) -> dict:
        """scale_guard.json's `post_freeze`: what the guard would have culled after the freeze (it culls nothing)."""
        fg, flagged = self.frozen_guard, self.frozen_guard["flagged"]
        out = {"rule": "no row is removed after the shell freezes; the guard only logs what it would cull",
               "rows_at_freeze": fg["rows"], "events": list(fg["events"]),
               "distinct_rows_flagged": 0 if flagged is None else int(flagged.sum())}
        if flagged is not None and bool(flagged.any()):
            s = current[flagged].detach()
            out.update(flagged_fg=int(flagged[:self.model.num_fg_gaussians].sum()),
                       flagged_final_max_scale_m=float(s.max()), flagged_final_median_scale_m=float(s.median()))
        return out

    def save_params(self):
        """`RUN/params.npz` in their layout (helpers.py:107-115): frame 0's dict carries the shared keys,
        ours and the mip filter, which they keep unstacked; every frame its `FRAME_KEYS`, stacked."""
        s = self.model

        def cpu(x):
            return x.detach().cpu().contiguous().numpy()

        def frame(t):
            return {k: cpu(s.params[f"{k}@{t}"]) for k in FRAME_KEYS}

        frame0 = {k: cpu(v) for k, v in s.params.items() if "@" not in k} | frame(0)
        if s.has_mip_filter:
            frame0["mip_filter"] = cpu(torch.cat([s.fg.mip_filter, s.bg.mip_filter]))
        out = [frame0, *(frame(t) for t in range(1, s.num_frames))]
        run = Path(self.work_dir)
        current = torch.exp(s.params["log_scales"]).amax(dim=-1)
        (run / "scale_guard.json").write_text(json.dumps({
            "format": "d3dgs-fit-scale-guard/1",
            "threshold_m": self.cfg.max_scale_growth,
            "pruned_growth_rows": self.scale_guard_pruned,
            "remaining_over_threshold": int((current > self.cfg.max_scale_growth).sum())
            if self.cfg.max_scale_growth > 0 else None,
            "final_max_scale_m": float(current.max().detach()),
            "post_freeze": self.frozen_guard_summary(current),
            "bg_growth": self.bg_growth_summary(),
            "bg_cull": getattr(self, "bg_cull_stats", None),
        }, indent=1) + "\n")
        self.T.save_params(out, run.name, run.parent.name, str(run.parent.parent))


def gpu_mem() -> dict:
    """This process's peak CUDA memory so far, in GiB: `allocated` (tensors) and `reserved` (the caching allocator);
    empty without CUDA."""
    if not torch.cuda.is_available():
        return {}
    return {"sys/gpu_mem_peak_gb": torch.cuda.max_memory_allocated() / 2**30,
            "sys/gpu_mem_reserved_peak_gb": torch.cuda.max_memory_reserved() / 2**30}


def refine(cfg, active=()):
    """Every frame of `cfg.params` refined into RUN = `cfg.work_dir`, resuming at its last checkpoint."""
    data = Panoptic(cfg.data_dir, cfg.num_frames or frames_of(cfg.params))
    T = upstream.load(data.root)
    tr = RefineHost(T, data, cfg, active)                               # ◆ the trainer façade (ctx.tr)
    data.load_entries(T)                                                # their get_dataset, every frame
    T.RENDER_HOOK = tr.model.render if any(m.name in HOOKED for m in tr.active) else None  # ◆ seam 2
    try:
        fit.fit(tr, freeze.run_epochs(cfg))                             # ◆ the shared loop; the last checkpoint
    finally:
        T.RENDER_HOOK = None
    tr.save_params()                                                    # RUN/params.npz
