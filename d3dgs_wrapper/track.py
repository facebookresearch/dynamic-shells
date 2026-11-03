# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The tracker (stage `init`): their `train()` (train.py:199-230 at the pinned commit, seam patch applied) re-stated,
calling their functions on their state in their order, with our hook points (◆) visible.

With every module off it is stock D3DGS: the same steps as their `train()`. With modules (the recipe's tracker
section) it is our tracker recipe: they join frame 0 once their density control is over (`MODULE_START`), the mesh
`--normal-warmup` iterations later. After frame 0 the shell freezes: our keys and the mip filter keep
frame 0's values, the camera cache frame 0's views, and milo's tets and the pivot graph are rebuilt once
from frame 0's final state, as a relaunch rebuilds them. Every later frame runs `--iters[1]` iterations of
their loss alone, then `--module-iters` more with our step terms. `--freeze-colours` fixes their colours
after frame 0 (their paper's behaviour; with modules or without). Four differences change no number with
every module off:
- seeding: their `train()` seeds nothing; `d3dgs_wrapper/api.py` seeds every generator either stage
  draws from (`seed`);
- `report_progress` (a no-grad render of camera 0 every 100 iterations, for tqdm) becomes tfevents
  at the same cadence;
- every frame boundary writes a checkpoint, and a relaunch resumes after the last one, where theirs
  exits if the output dir exists (`scripts/train.py` leaves a finished run alone);
- once their `params.npz` is written, the per-frame resume files it holds are dropped.

`--gw0-root` (`gw0.py`) replaces frame 0's fit with a Gaussian Wrapping per-frame run's Gaussians and tracks from
frame 1; off by default.
"""

import shutil
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass, fields, make_dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import tyro
from loguru import logger as guru
from torch.utils.tensorboard import SummaryWriter

from d3dgs_wrapper import gw0, upstream
from d3dgs_wrapper.data import Panoptic
from d3dgs_wrapper.scene import HOOKED, KEYS, PER_CAMERA, Scene, module_lrs, restore
from dynamic_shells.core import checkpoint
from dynamic_shells.plugin import config as plugin_config, hooks, module
from dynamic_shells.plugin.ctx import Ctx

UPSTREAM = "d3dgs.track"
#: `--core.trainer.*` flags the tracker accepts and ignores: it checkpoints at every frame boundary,
#: and their density control runs on frame 0's schedule; its shell freezes after frame 0, whatever the flag.
IGNORED = ("checkpoint_every", "control_epochs", "freeze_shell_after")
#: Their density control: rounds at 500 <= i <= 5000, every 100 iterations of frame 0 (external.py:166-169).
ROUNDS = range(500, 5001, 100)
#: Frame 0's iteration where modules join: past their last density round, so no row edit follows.
MODULE_START = ROUNDS[-1] + 1


@dataclass
class TrackConfig:
    """`work_dir` = RUN, written as `<OUTPUT_ROOT>/<exp>/<seq>/` in their layout: params.npz, plus
    cfg.yaml, frames/ and checkpoints/.

    The `gw0_*` options (`gw0.py`): frame 0 comes from a Gaussian Wrapping per-frame run's
    Gaussians instead of their `init_pt_cld` fit, and the tracker tracks frames 1.. unchanged. Off by default.
    """

    work_dir: str
    data_dir: str  # a Panoptic scene in their layout: train_meta.json, ims/, seg/, init_pt_cld.npz
    iters: tuple[int, int] = (10000, 2000)  # their iterations at frame 0 (with --gw0-root: --gw0-adapt-iters), and
    # at every later frame
    num_frames: int = 0  # 0: every frame of train_meta.json; N >= 2: the first N
    freeze_colours: bool = False  # their colours fixed after frame 0 (as their paper)
    module_iters: int = 2000  # with modules: per later frame, iterations with our step terms after theirs alone
    normal_warmup: int = 3000  # with modules: frame-0 iterations the normal field trains before the mesh
    gw0_root: str = ""  # frame 0 from the root of the GW frame-0 fits, which names the scene's cloud (`gw0.FRAME0_PLY`)
    gw0_iteration: int = 30000  # the GW fits' iteration directory
    gw0_adapt_iters: int = 5000  # frame-0 iterations that fit only what the GW cloud does not supply (and their
    # per-camera cam_m/cam_c, GW's are not in the PLY)
    gw0_train_appearance: bool = False  # adapt RGB DC + opacity at D3DGS lrs; geometry remains exactly GW


def config_class(modules) -> type:
    """`TrackConfig` plus one group per module group (`--core.trainer.seed`, ...)."""
    return make_dataclass("D3DGSTrackConfig", plugin_config.groups(modules), bases=(TrackConfig,),
                          kw_only=True)


def build_config(args=None, modules=None):
    """Parse `args` (default `sys.argv`) and run every registry check for the tracker; -> the cfg,
    with absolute `work_dir` and `data_dir` (cfg.yaml records them; the evaluator reads `data_dir`)."""
    modules = module.discover() if modules is None else modules
    cfg = tyro.cli(config_class(modules), args=args)
    plugin_config.check_switches(cfg, modules, UPSTREAM)
    if module.activate(cfg, modules, UPSTREAM):
        if cfg.gw0_root:  # frame 0 is the GW cloud; its adaptation replaces --iters[0]
            if cfg.gw0_adapt_iters <= cfg.normal_warmup:
                raise ValueError(f"modules join the GW frame 0 at iteration 0 and the mesh {cfg.normal_warmup} "
                                 f"later: --gw0-adapt-iters {cfg.gw0_adapt_iters} leaves no frame-0 iteration for it")
        elif cfg.iters[0] <= MODULE_START + cfg.normal_warmup:
            raise ValueError(f"modules join frame 0 at iteration {MODULE_START} and the mesh {cfg.normal_warmup} later: "
                             f"--iters {cfg.iters[0]} {cfg.iters[1]} leaves no frame-0 iteration for it")
    trainer, default = cfg.core.trainer, type(cfg.core.trainer)()
    for f in fields(trainer):
        if f.name in IGNORED and getattr(trainer, f.name) != getattr(default, f.name):
            guru.warning(f"--core.trainer.{f.name.replace('_', '-')} has no effect on the D3DGS tracker")
    return replace(cfg, work_dir=str(Path(cfg.work_dir).absolute()), data_dir=str(Path(cfg.data_dir).absolute()))


class TrackHost:
    """The tracker's trainer façade (`plugin/contract.py`'s `Trainer`, `ctx.tr`): their Adam,
    accumulators and run dir, and the hook points of `track.py`. With no module each hook does only what
    their `train()` does there. It holds their `params` / `variables` dicts, which their functions update
    in place and return (D3DGS at 7dbbd4d); `save` checks that they still do.

    Modules (`modules`) join at frame 0's `MODULE_START`, past their density control: the rows go fg
    first, our keys are allocated, and `active` fills (`start_modules`). The mesh waits `--normal-warmup`
    iterations more (`mesh_start`), so the normal field trains before the first carve. After frame 0 the
    shell freezes (`freeze_shell`): our keys at lr 0, the mip filter and the camera cache's views as they
    are, milo's tets and the pivot graph rebuilt once from frame 0's final state, then kept.

    Run state in `work_dir`: `frames/{t:04d}.npz` (frame t's output, their `params2cpu`) and
    `checkpoints/last.ckpt` (params, Adam, variables, the scene's row buffers, RNG and module state after
    the last finished frame), both written at every frame boundary; a relaunch resumes after that frame
    and rebuilds the frozen shell as the uncut run did. `finish` drops `frames/` once their params.npz
    holds it.
    """

    def __init__(self, T, params, variables, optimizer, data, active, cfg, rounds=ROUNDS):
        self.T, self.data = T, data
        n = data.num_frames
        self.cfg = SimpleNamespace(**vars(cfg), num_epochs=n)  # milo's `after_save` reads it
        self.modules, self.active = list(active), []  # `active` fills at `start_modules`
        self.model = Scene(params, variables, n, T=T)
        self.optimizer, self.optimizers = optimizer, {"d3dgs": optimizer}
        self.device = params["means3D"].device
        self.work_dir = cfg.work_dir
        self.shell_frozen = False
        #: Frame 0's density-control rounds; empty on the GW frame 0, which runs none (`gw0.py`).
        self.rounds = tuple(rounds)
        self.first_module_step = self.mesh_start = 0
        self.i = 0
        self.writer = SummaryWriter(cfg.work_dir)

    def start_modules(self, step: int):
        """Frame 0 past their density control (no row edit after `ROUNDS`): rows fg first, our keys
        allocated and committed into their Adam, every module set up, the render hook on."""
        m = self.model
        if not m.partitioned:
            m.partition(self.optimizer, m.variables)
        for mod in self.modules:  # idempotent: a resumed checkpoint already holds our keys
            mod.alloc(m)
        m.commit(self.optimizer, module_lrs(self.modules))
        self.active = self.modules  # setups look each other up here
        self.first_module_step, self.mesh_start = step, step + self.cfg.normal_warmup
        for mod in sorted(self.modules, key=lambda x: x.service):  # services last
            mod.setup(self)
        self.T.RENDER_HOOK = m.render if any(x.name in HOOKED for x in self.active) else None
        guru.info(f"modules on at step {step} ({m.num_gaussians} gaussians, {m.num_fg_gaussians} fg); the mesh "
                  f"from step {self.mesh_start}")

    @property
    def epoch(self) -> int:
        return len(self.model.frames)  # frames finished (milo writes its live mesh once all are)

    def output(self, frame: dict, t: int) -> dict:
        """Frame `t`'s output (their `params2cpu`), plus frame 0's mip filter, which `ours` renders with."""
        if t == 0 and self.model.has_mip_filter:
            m = self.model
            frame["mip_filter"] = torch.cat([m.fg.mip_filter, m.bg.mip_filter]).detach().cpu().numpy()
        return frame

    @property
    def running_stats(self):
        """Their accumulators as (G,) rows, fg then bg like every read of the scene: gathered copies while
        their rows interleave, views once partitioned. Only density modules read them, and none runs on
        the tracker."""
        v, o = self.model.variables, self.model.order  # re-read: their functions replace the tensors
        return {"xys_grad_norm_acc": v["means2D_gradient_accum"][o], "vis_count": v["denom"][o],
                "max_radii": v["max_2D_radius"][o]}

    @property
    def control_over(self) -> bool:
        return self.shell_frozen or not self.rounds or self.i > self.rounds[-1]

    def rig(self):
        return self.data.rig([0])  # the shell is built at frame 0, then frozen

    @contextmanager
    def step(self, curr, t: int, i: int, step: int):
        """The context of iteration `i` of frame `t` on their dataset entry `curr`; step-stage hooks; the
        render hook captures into `ctx.rendered`."""
        self.model.live, self.i = t, i
        with hooks.step(step, self.model, self, self.data.batch(curr) if self.active else None) as ctx:
            self.model.capture = ctx.rendered
            try:
                yield ctx
            finally:
                self.model.capture = None

    def losses(self, ctx, loss, terms: bool = True):
        """Their loss plus, with `terms`, every step-stage module term; the total is kept for the control
        round."""
        if not terms or not self.active:
            ctx.loss = loss.detach()
            return loss
        if ctx.rendered:
            ctx.rendered_all = {k: torch.cat([r[k] for r in ctx.rendered]) for k in ctx.rendered[0]}
        loss = hooks.losses(ctx, loss)
        if not loss.isfinite():
            raise FloatingPointError(f"non-finite loss at frame {self.model.live}, iteration {self.i}")
        return loss

    def control(self, ctx):
        """After backward and their `densify` (frame 0 only, train.py:222-223, where it accumulates
        every iteration and edits rows in `ROUNDS`): `after_control`, then the tfevents at their
        `report_progress` cadence."""
        t, i = self.model.live, self.i
        done = hooks.control(ctx)
        hooks.after_control(done, t == 0 and i in self.rounds)
        if i % 100 == 0:
            for k, v in {"train/loss": float(ctx.loss), "train/num_gaussians": self.model.num_gaussians,
                         "train/frame": t, **ctx.flush(), **done.flush()}.items():
                self.writer.add_scalar(k, v, ctx.step)

    def freeze_shell(self, step: int):
        """After frame 0 (theirs freezes opacities, scales and cams in `initialize_post_first_timestep`): our
        keys (normals, occupancy) at lr 0, and with `--freeze-colours` their colours too (as their paper).
        The modules see `shell_frozen`: the mip filter stops refreshing, the camera cache
        keeps frame 0's views, milo stops re-anchoring and re-tetrahedralizing, the pivot graph stops
        rebuilding. One `after_control` round drops milo's tets and the pivot graph, which the next step
        rebuilds from frame 0's final state, exactly as a relaunch does."""
        frozen = {k for k in self.model.params if k not in KEYS.values() and k not in ("seg_colors", *PER_CAMERA)}
        if self.cfg.freeze_colours:
            frozen.add("rgb_colors")
        for g in self.optimizer.param_groups:
            if g["name"] in frozen:
                g["lr"] = 0.0
        self.shell_frozen = True
        hooks.after_control(Ctx(step, model=self.model, tr=self), ran=True)

    def save(self, t: int, step: int, params, variables):
        """Frame `t` is finished: its output, then the checkpoint that resumes after it, of their
        `params` and `variables` as `track.py` holds them."""
        if params is not self.model.params or variables is not self.model.variables:
            raise RuntimeError("their functions returned new params/variables dicts: the façade (and "
                               "its hooks) read the old ones; rebind them in TrackHost")
        run = Path(self.work_dir)
        frame = self.model.frames[t]
        checkpoint.write_atomic(run / "frames" / f"{t:04d}.npz", lambda f: np.savez(f, **frame))
        path = run / "checkpoints" / "last.ckpt"
        checkpoint.save_atomic(path, {
            "t": t, "step": step, "params": {k: v.detach() for k, v in params.items()},
            "optimizer": self.optimizer.state_dict(),
            "variables": {k: v.detach() if torch.is_tensor(v) else v for k, v in variables.items()
                          if k != "means2D"},  # the step's render input, rebuilt by every get_loss
            "scene": self.model.state(), "rng": checkpoint.rng_state(), "extra_state": hooks.extra_state(self.active),
            "first_module_step": self.first_module_step})
        self.writer.flush()
        hooks.after_save(self, step, path)

    def finish(self):
        """Their params.npz is written: drop `frames/`, which it holds. One cut short (no zip
        directory) keeps them, and a relaunch rewrites it."""
        run = Path(self.work_dir)
        if zipfile.is_zipfile(run / "params.npz"):
            shutil.rmtree(run / "frames", ignore_errors=True)

    def resume(self) -> tuple[int, int]:
        """-> (first frame to track, step). A relaunch restores the state after the last finished
        frame into their dicts and Adam (in place, which their functions expect) and reloads
        `frames`."""
        path = Path(self.work_dir) / "checkpoints" / "last.ckpt"
        if not path.exists():
            return 0, 0
        ck = torch.load(path, map_location=self.device, weights_only=False)
        restore(self.optimizer, self.model.params, ck["params"], ck["optimizer"])  # frozen keys at lr 0
        self.model.variables.clear()
        self.model.variables.update(ck["variables"])
        checkpoint.set_rng_state(ck["rng"])
        self.shell_frozen = True  # frame 0 is finished
        if self.modules:  # frame 0 started them; their keys came back with the params (frozen, lr 0)
            self.model.partitioned = True
            self.model.load_state(ck["scene"])  # the mip filter
            hooks.load_extra_state(self.modules, ck["extra_state"])
            self.start_modules(ck.get("first_module_step", 0))
        frames = []
        for t in range(ck["t"] + 1):
            with np.load(Path(self.work_dir) / "frames" / f"{t:04d}.npz") as z:
                frames.append(dict(z))
        self.model.frames[:] = frames
        self.model.live = ck["t"] + 1
        return ck["t"] + 1, ck["step"]


def track(cfg, active=()):
    """Their `train(seq, exp)` into RUN = `cfg.work_dir`, resuming after its last finished frame.

    With `--gw0-root` frame 0 is not fitted: it is a Gaussian Wrapping per-frame
    run's Gaussians, converted into their params (`gw0.py`), recorded in `RUN/gw0.json`, and adapted for
    `--gw0-adapt-iters` iterations in which only what the GW cloud does not supply trains — our own keys and
    their per-camera `cam_m`/`cam_c`. Their density control never runs, so modules
    join at iteration 0. Frames 1.. are tracked exactly as they always are, and everything downstream (frame
    outputs, `params.npz`, `checkpoints/last.ckpt`, the refine) is unchanged.
    """
    data = Panoptic(cfg.data_dir, cfg.num_frames)
    T = upstream.load(data.root)
    md, seq = data.meta, data.seq
    p = gw0.plan(cfg, data)                                              # ◆ GW frame 0, or None
    if p is None:
        params, variables = T.initialize_params(seq, md)                 # train.py:205
    else:
        gw0.ensure(p, seq, Path(data.root) / seq)                      # ◆ made first if missing (scripts/frame0.py)
        params, variables, record = gw0.initialize_params(p, md)         # ◆ frame 0 = the GW cloud
        guru.info(gw0.summary(record))
        gw0.write_provenance(cfg.work_dir, record)
    optimizer = T.initialize_optimizer(params, variables)               # train.py:206
    # Capture the stock tracker lrs before resume: a frame-0 checkpoint contains GW adaptation's zero geometry lrs.
    track_lrs = {g["name"]: float(g["lr"]) for g in optimizer.param_groups}
    n_frames = data.num_frames
    tr = TrackHost(T, params, variables, optimizer, data, list(active), cfg,
                   rounds=() if p else ROUNDS)                           # ◆ the trainer façade (ctx.tr)
    out = tr.model.frames                                                # their output_params
    t0, step = tr.resume()                                               # ◆ a relaunch: after its last frame
    if p is not None and t0 == 0:
        guru.info(f"gw0 frame-0 lrs: {gw0.freeze_supplied(optimizer, p.train_appearance)}")
    try:
        for t in range(t0, n_frames):
            dataset, todo = T.get_dataset(t, md, seq), []
            if t > 0:  # its prev_col aliases the colours it trains (train.py:156): their colour term is 0, kept
                if p is not None:
                    # `freeze_supplied` is frame-0 adaptation only: restore the tracking lrs (fresh or resumed)
                    # before their per-timestep parameter replacement, which preserves each optimizer group's lr.
                    guru.info(f"gw0 tracking lrs: {gw0.restore_tracking_lrs(optimizer, track_lrs, cfg.freeze_colours)}")
                params, variables = T.initialize_per_timestep(params, variables, optimizer)
            # Frame 0 adds our terms once `start_modules` fills `active`; a later frame runs their loss alone,
            # then `--module-iters` more iterations with our terms. On the GW frame 0 there is no fit of theirs:
            # every one of its iterations is adaptation, with our terms on from the first.
            if t == 0 and p is not None:
                n_theirs, n_ours, start_at = 0, cfg.gw0_adapt_iters, 0
            else:
                n_theirs = cfg.iters[t > 0]
                n_ours = cfg.module_iters if t > 0 and tr.modules else 0
                start_at = MODULE_START
            for i in range(n_theirs + n_ours):
                if t == 0 and i == start_at and tr.modules:
                    tr.start_modules(step)                               # ◆ past their density control
                curr = T.get_batch(todo, dataset)
                with tr.step(curr, t, i, step) as ctx:                   # ◆ pre_step
                    loss, variables = T.get_loss(params, curr, variables, t == 0)
                    loss = tr.losses(ctx, loss, terms=t == 0 or i >= n_theirs)  # ◆ + the step-stage terms
                loss.backward()
                with torch.no_grad():
                    if t == 0 and p is None:
                        params, variables = T.densify(params, variables, optimizer, i)
                    tr.control(ctx)                                      # ◆ after_control, tfevents
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                step += 1
            out.append(tr.output(T.params2cpu(params, t == 0), t))      # ◆ + frame 0's mip filter
            if t == 0:
                variables = T.initialize_post_first_timestep(params, variables, optimizer)
                tr.freeze_shell(step)                                    # ◆ the shell, rebuilt once
            tr.save(t, step, params, variables)                          # ◆ frames/, checkpoints/last.ckpt
    finally:
        T.RENDER_HOOK = None  # set by `start_modules`: it names this run's scene
    run = Path(cfg.work_dir).absolute()
    T.save_params(out, run.name, run.parent.name, str(run.parent.parent))  # RUN/params.npz
    if p is not None:
        guru.info(f"gw0 tracking guard: {gw0.write_tracking_guard(run, out)}")
    tr.finish()                                                          # ◆ drops frames/
