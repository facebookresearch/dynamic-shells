# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""`ShellsTrainer`: upstream `Trainer` plus the module hook points, and the shared fit loop's host
(`dynamic_shells.core.fit.Host`); `fit` runs upstream's `run_training.main` with it.

With no active module every override reduces to its `super()` call and the loop to upstream's
`train_step` and epoch loop, so an all-off run is stock SoM, except that checkpoints land at epoch ends.
"""

import gc
import os
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import ClassVar

import torch
import yaml
from loguru import logger as guru
from tqdm import tqdm

from flow3d.data.utils import to_device
from flow3d.trainer import Trainer

from dynamic_shells.core import checkpoint, fit as fit_loop, freeze
from dynamic_shells.plugin import hooks, module
from dynamic_shells.plugin.ctx import Ctx
from som_wrapper import frames, som
from som_wrapper.scene_model import ShellSceneModel


class ShellsTrainer(Trainer):
    cfg: ClassVar = None
    active: ClassVar[list] = []  # module instances in (stage, order)
    ctx = None
    start_step = 0  # the loaded checkpoint's step
    epoch_start = 0  # the step `set_epoch` ran at
    pending = None  # the path of a mid-epoch save, written at the next `set_epoch`
    loader = validator = pbar = None  # `fit`'s: the train DataLoader, upstream's Validator, the progress bar
    # The frozen-shell phase (`--core.trainer.freeze-shell-after`, `core/freeze.py`): `shell_frozen` from the
    # freeze step on; the mip filter keeps refreshing (`mip_frozen`: only the tracker's follows its shell).
    shell_frozen = mip_frozen = False

    @classmethod
    def bind(cls, cfg, modules=None):
        """A subclass bound to `cfg` and its active modules: the `trainer_cls` of upstream `main`."""
        active = [m(m.cfg_of(cfg)) for m in module.activate(cfg, modules)]
        guru.info(f"losses on: {', '.join(module.enabled_losses(cfg, modules)) or 'none'}")
        return type(cls.__name__, (cls,), {"cfg": cfg, "active": active})

    @classmethod
    def init_from_checkpoint(cls, path, device, use_2dgs, *args, **kw):
        guru.info(f"Loading checkpoint from {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if "rng" in ckpt:  # an init's (`som_wrapper.api.init`): its generators carry on, as in one process
            checkpoint.set_rng_state(ckpt["rng"])
        model = ShellSceneModel.bind(cls.active).from_state_dict(ckpt["model"]).to(device)
        model.use_2dgs = use_2dgs
        tr = cls(model, device, *args, **kw)
        if "optimizers" in ckpt:
            load_param_state(tr.optimizers, ckpt["optimizers"], "optimizer")
        if "schedulers" in ckpt:
            load_param_state(tr.scheduler, ckpt["schedulers"], "scheduler")
        tr.global_step = tr.start_step = ckpt.get("global_step", 0)
        tr.set_epoch(ckpt.get("epoch", 0))
        return tr, tr.epoch

    def __init__(self, model, device, lr_cfg, *args, **kw):
        if model.has_mip_filter and not any(m.name == "rendering.mip" for m in self.active):
            raise ValueError("the checkpoint carries a 3D mip filter, which would be dropped "
                             "with rendering.mip off; add --rendering.mip.on")
        for m in self.active:
            m.alloc(model)
        if self.cfg is not None:
            kw.setdefault("checkpoint_every", self.cfg.core.trainer.checkpoint_every)
        super().__init__(model, device, lr_cfg, *args, **kw)
        if self.control_epochs:  # open until `set_epoch` reaches it; a copy, `cfg.optim` stays as given
            self.optim_cfg = replace(self.optim_cfg, stop_control_steps=sys.maxsize,
                                     stop_control_by_screen_steps=sys.maxsize)
        for m in sorted(self.active, key=lambda m: m.service):
            m.setup(self)

    @property
    def control_epochs(self) -> int:
        return self.cfg.core.trainer.control_epochs if self.cfg is not None else 0

    @property
    def control_over(self) -> bool:
        """Density control has run its last round, which rebuilt the tets."""
        return self.global_step >= self.optim_cfg.stop_control_steps

    def set_epoch(self, epoch):
        super().set_epoch(epoch)
        self.epoch_start = self.global_step
        if 0 < self.control_epochs <= epoch:
            c = self.optim_cfg
            c.stop_control_steps = c.stop_control_by_screen_steps = min(c.stop_control_steps, self.global_step)
        if self.pending:
            self.save_checkpoint(self.pending)

    def compute_losses(self, batch):
        model = self.model
        self.ctx = ctx = Ctx(self.global_step, model=model, tr=self, batch=batch, rendered=[])
        model.capture, model._in_step = ctx.rendered, True
        try:
            if not model.fg.params["means"].isfinite().all():
                raise FloatingPointError(f"non-finite fg means at step {self.global_step}")
            if self.loader is not None:  # the frozen-shell phase, from its step on (`core/freeze.py`)
                freeze.update(self, self.cfg.num_epochs * len(self.loader))
            hooks.pre_step(ctx)
            model._pose_calls = 0
            loss, stats, *rest = super().compute_losses(batch)
        finally:
            model.capture, model.drop_tracks, model._in_step = None, False, False
        assert len(ctx.rendered) == len(batch["imgs"]), "a render escaped or joined the capture"
        loss = hooks.losses(ctx, loss, stats)  # after upstream's step state is reset
        stats.update(ctx.flush())
        stats["train/loss"] = loss.item()  # upstream's value lacks the terms above
        if not loss.isfinite():
            raise FloatingPointError(f"non-finite loss at step {self.global_step}: {stats}")
        self.ctx = Ctx(self.global_step, model=model, tr=self, batch=batch, loss=loss.detach())
        return loss, stats, *rest

    def _track_predictions(self, rendered_all, target_Ks, query_tracks_2d, masks, B, N, H, W):
        self.ctx.rendered_all = rendered_all
        uv, depth, sel = super()._track_predictions(rendered_all, target_Ks, query_tracks_2d, masks, B, N, H, W)
        if (shift := getattr(self.ctx, "tracks_shift", None)) is not None:
            uv = uv - shift
        # The call sites index `[sel][visibles]` against torch.cat(target_tracks_2d).
        p_all = N * sum(len(q) for q in query_tracks_2d)
        assert (uv.shape[-1] == 2 and depth.shape[-1] == 1 and sel.shape == uv.shape[:-1] == depth.shape[:-1]
                and int(sel.sum()) == p_all and bool(depth.min() >= 1e-6)), "track contract"
        return uv, depth, sel

    def run_control_steps(self):
        step, cfg, model = self.global_step, self.optim_cfg, self.model
        if self.shell_frozen and step < cfg.stop_control_steps:
            # No row is removed (or added) after the shell freezes, so density control ends there
            guru.info(f"density control ends at the shell freeze, step {step} (it was to run to {cfg.stop_control_steps})")
            cfg.stop_control_steps = step
            cfg.stop_control_by_screen_steps = min(cfg.stop_control_by_screen_steps, step)
        # The only False path of `_prepare_control_step`; super() calls it, and a second call
        # would accumulate `running_stats` twice.
        ready = model._current_radii is not None and model._current_xys is not None
        ran = (ready and step > cfg.warmup_steps and step % cfg.control_every == 0
               and step < cfg.stop_control_steps)
        self.ctx = ctx = Ctx(step, model=model, tr=self, batch=getattr(self.ctx, "batch", None),
                             loss=getattr(self.ctx, "loss", None))
        super().run_control_steps()
        hooks.after_control(ctx, ran)
        self.log_dict(ctx.flush())

    def edits(self, phase):
        """(G,) masks over fg then bg that the `control` hooks fill, outside the raw view."""
        return hooks.edits(self.ctx, phase)

    def _densify_control_step(self, global_step):
        e = self.edits("densify")
        if e.veto:
            return
        # Split and dup both AND `grad > threshold`, so these writes force and exclude exactly.
        acc = self.running_stats["xys_grad_norm_acc"]
        if e.force is not None:
            acc[e.force] = torch.inf
        if e.exclude is not None:
            acc[e.exclude] = 0.0
        if e.limit is not None:  # a candidate adds at most two rows (split and dup): keep the top limit // 2
            grad = acc / self.running_stats["vis_count"].clamp_min(1)
            cand = grad > self.optim_cfg.densify_xys_grad_threshold
            keep = max(e.limit, 0) // 2
            if int(cand.sum()) > keep:
                drop = cand.clone()
                drop[grad.masked_fill(~cand, -1.0).topk(keep).indices] = False
                acc[drop] = 0.0
                guru.info(f"densify: {int(drop.sum())} of {int(cand.sum())} candidates held back by the cap")
        with self.model.raw_view():
            super()._densify_control_step(global_step)

    def _cull_control_step(self, global_step):
        e = self.edits("cull")
        if e.protect is not None:
            self.running_stats["max_radii"][e.protect] = 0.0
        with self.model.raw_view(), self.model.cull_view(e.cull, e.protect):
            super()._cull_control_step(global_step)

    @torch.no_grad()
    def cull_rows(self, mask):
        """Remove the (G,) rows `mask` outside the density-control window (milo's small-cluster prune): every
        per-gaussian param of each part (ours included) with its Adam state, the row buffers and the running
        stats, as upstream's `_cull_control_step`; then `after_control(ran=True)`. Refused once the shell is frozen
        (no prune after the freeze)."""
        model, n = self.model, self.model.num_fg_gaussians
        if self.shell_frozen:
            guru.warning(f"frozen shell @ step {self.global_step}: {int(mask.sum())} gaussians ({int(mask[:n].sum())} "
                         "fg) NOT culled (no prune after the freeze)")
            return
        for part, m in (("fg", mask[:n]), ("bg", mask[n:])):
            gp = getattr(model, part)
            if gp is None or not bool(m.any()):
                continue
            for name, new in gp.cull_params(m).items():
                if (opt := self.optimizers.get(f"{part}.params.{name}")) is not None:
                    cull_in_optim(opt, new, ~m)
        for k, v in self.running_stats.items():
            self.running_stats[k] = v[~mask]
        guru.info(f"culled {int(mask.sum())} gaussians ({int(mask[:n].sum())} fg) outside the control window at "
                  f"step {self.global_step}, {model.num_gaussians} left")
        hooks.after_control(Ctx(self.global_step, model=model, tr=self, batch=getattr(self.ctx, "batch", None)),
                            ran=True)

    def save_checkpoint(self, path):
        if self.global_step != self.epoch_start:  # a relaunch restarts the saved epoch at its first batch
            self.pending = path
            return
        self.pending = None
        # Windows: a deny-write scanner (Defender) on `path` lets go within seconds, so wait. Not
        # write-then-os.replace: that fails while a viewer reads the ckpt, where torch.save succeeds.
        for wait in (2, 4, 8, 16, 32, None):
            try:
                super().save_checkpoint(path)
                break
            except (OSError, RuntimeError) as e:  # torch's is a RuntimeError, "File ... cannot be opened."
                if wait is None or (isinstance(e, RuntimeError) and "cannot be opened" not in str(e)):
                    raise
                guru.warning(f"checkpoint write failed ({e}); retrying in {wait}s")
                time.sleep(wait)
        gc.collect()  # torch.save's local PyTorchPickler forms a cycle that keeps the storages past the save
        hooks.after_save(self, self.global_step, path)

    # The shared loop's host (`fit_loop.Host`): upstream's `train_step` (trainer.py:166-199) in its parts,
    # and `run_training.main`'s epoch loop (run_training.py:148-170) around them.

    def train_step(self, batch):
        """Upstream's `train_step`, as the shared loop runs it; -> the step's loss."""
        return fit_loop.step(self, batch).item()

    def begin_epoch(self):
        self.set_epoch(self.epoch)

    def batches(self):
        for batch in self.loader:
            yield to_device(batch, self.device)

    def forward(self, batch):
        if self.viewer is not None:  # upstream's viewer: waits out a pause, held until control is over
            while self.viewer.state.status == "paused":
                time.sleep(0.1)
            self.viewer.lock.acquire()
        loss, self.stats, *self.rays = self.compute_losses(batch)
        return loss

    def optimize(self):
        for opt in self.optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        for sched in self.scheduler.values():
            sched.step()

    def control(self):
        self.log_dict(self.stats)
        self.global_step += 1
        self.run_control_steps()
        if self.viewer is not None:
            self.viewer.lock.release()
            self.viewer.state.num_train_rays_per_sec = self.rays[1]
            if self.viewer.mode == "training":
                self.viewer.update(self.global_step, self.rays[0])
        if self.pbar is not None:
            self.pbar.set_description(f"Loss: {self.stats['train/loss']:.6f}")

    def checkpoint(self):
        if self.global_step % self.checkpoint_every == 0:
            self.save_checkpoint(f"{self.work_dir}/checkpoints/last.ckpt")

    def end_epoch(self):
        """Upstream's validation and train videos at an epoch's end."""
        epoch, c = self.epoch, self.cfg
        if self.validator is not None:
            if (epoch > 0 and epoch % c.validate_every == 0) or epoch == freeze.run_epochs(c) - 1:
                self.log_dict(self.validator.validate())
            if (epoch > 0 and epoch % c.save_videos_every == 0) or epoch == freeze.run_epochs(c) - 1:
                self.validator.save_train_videos(epoch)
        self.epoch += 1
        if self.pbar is not None:
            self.pbar.update()

    def finish(self):
        """The last checkpoint, saved as epoch `num_epochs` (a relaunch is then a no-op): mid-epoch, so held
        until `set_epoch` writes it, once."""
        if self.global_step > self.start_step:
            self.save_checkpoint(str(Path(self.work_dir) / "checkpoints" / "last.ckpt"))
            self.set_epoch(freeze.run_epochs(self.cfg))


def fit(cfg, trainer_cls):
    """Upstream `run_training.main(cfg, trainer_cls)` (run_training.py:82-170): its setup re-stated on their
    functions, then the shared loop, which ends with the last checkpoint."""
    rt = som.load_script("run_training")
    rt.backup_code(cfg.work_dir)
    train_dataset, train_video_view, val_img_dataset, val_kpt_dataset = rt.get_train_val_datasets(
        cfg.data, load_val=True)
    guru.info(f"Training dataset has {train_dataset.num_frames} frames")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg.work_dir, exist_ok=True)
    with open(f"{cfg.work_dir}/cfg.yaml", "w") as f:
        yaml.dump(asdict(cfg), f, default_flow_style=False)
    ckpt_path = f"{cfg.work_dir}/checkpoints/last.ckpt"
    rt.initialize_and_checkpoint_model(cfg, train_dataset, device, ckpt_path, vis=cfg.vis_debug, port=cfg.port)
    frames.compact(train_dataset, val_img_dataset)  # host RAM: the frames as 8-bit codes, the same values
    tr, start_epoch = trainer_cls.init_from_checkpoint(ckpt_path, device, cfg.use_2dgs, cfg.lr, cfg.loss, cfg.optim,
                                                       work_dir=cfg.work_dir, port=cfg.port)
    tr.loader = rt.DataLoader(train_dataset, batch_size=cfg.batch_size, num_workers=cfg.num_dl_workers,
                              persistent_workers=True, collate_fn=rt.BaseDataset.train_collate_fn)
    if train_video_view is not None or val_img_dataset is not None or val_kpt_dataset is not None:
        one = lambda d: rt.DataLoader(d, batch_size=1) if d else None  # noqa: E731
        tr.validator = rt.Validator(model=tr.model, device=device, train_loader=one(train_video_view),
                                    val_img_loader=one(val_img_dataset), val_kpt_loader=one(val_kpt_dataset),
                                    save_dir=cfg.work_dir)
    guru.info(f"Starting training from {tr.global_step=}")
    tr.pbar = tqdm(initial=start_epoch, total=freeze.run_epochs(cfg))
    fit_loop.fit(tr, freeze.run_epochs(cfg))  # --core.trainer.frozen-scale: its extra epochs after num_epochs


def cull_in_optim(opt, new, keep):
    """Upstream's `remove_from_optim` for one param, also where Adam holds no state yet (theirs then returns
    before rebinding the group)."""
    old = opt.param_groups[0]["params"][0]
    state = opt.state.pop(old, None)
    if state:
        for k, v in state.items():
            if k != "step" and torch.is_tensor(v) and v.dim() > 0:
                state[k] = v[keep]
        opt.state[new] = state
    opt.param_groups[0]["params"] = [new]


def load_param_state(current: dict, saved: dict, what: str):
    """Restore per-parameter optimizer or scheduler state, key by key.

    A key the ckpt lacks (a param switched on at resume) or holds at another shape
    (`occupancy` after a pivot-count change, which would fail only at the first
    `step()`) starts fresh, as it would on a fresh run.
    """
    for k, v in current.items():
        if k not in saved:
            guru.info(f"No saved {what} state for {k!r}; starting it fresh")
        elif not _fits(v, saved[k]):
            guru.warning(f"Saved {what} state for {k!r} does not fit the parameter's shape; "
                         "starting it fresh")
        else:
            v.load_state_dict(saved[k])


def _fits(opt, saved) -> bool:
    # torch pairs saved state index i with the i-th param in `param_groups` order. Schedulers
    # have no param_groups and always fit; 0-dim entries (Adam's `step`) are not compared.
    groups = getattr(opt, "param_groups", None)
    if groups is None or "state" not in saved:
        return True
    params = [p for g in groups for p in g["params"]]
    return all(int(i) < len(params) and all(v.shape == params[int(i)].shape for v in e.values()
                                            if torch.is_tensor(v) and v.dim() > 0)
               for i, e in saved["state"].items())
