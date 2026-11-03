# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The module hooks (`module.py`) in a training step, for every driver: SoM's `ShellsTrainer` (inside
upstream's trainer, its step context its own), the D3DGS tracker and refine. `tr.active` holds the
module instances in `(stage, order)`; with none every call is a no-op."""

from contextlib import contextmanager
from types import SimpleNamespace

from dynamic_shells.plugin.ctx import Ctx


@contextmanager
def step(step: int, model, tr, batch):
    """The step's context (`ctx.rendered` collects its renders): `pre_step`, then the forward inside."""
    ctx = Ctx(step, model=model, tr=tr, batch=batch, rendered=[])
    pre_step(ctx)
    yield ctx


def pre_step(ctx) -> None:
    for m in ctx.tr.active:
        m.pre_step(ctx)


def losses(ctx, loss, stats: dict | None = None):
    """`loss` plus every step-stage term (milo runs the `global` and `view` stages itself), their stats
    into `stats` if given; the detached total is kept for the control round."""
    for m in ctx.tr.active:
        if m.stage == "step" and (out := m.loss(ctx)) is not None:
            loss = loss + out[0]
            if stats is not None:
                stats.update(out[1])
    ctx.loss = loss.detach()
    return loss


def control(ctx) -> Ctx:
    """The control round's context, after the loss: the step's batch and total, no renders."""
    return Ctx(ctx.step, model=ctx.model, tr=ctx.tr, batch=ctx.batch, loss=ctx.loss)


def edits(ctx, phase: str) -> SimpleNamespace:
    """The (G,) masks over fg then bg that the `control` hooks fill for `phase` ("densify" | "cull")."""
    e = SimpleNamespace(phase=phase, veto=False, force=None, exclude=None, cull=None, protect=None, limit=None)
    for m in ctx.tr.active:
        m.control(ctx, e)
    return e


def after_control(ctx, ran: bool) -> None:
    """After every step; `ran` after a round that edited rows. Services drop their state first."""
    for m in sorted(ctx.tr.active, key=lambda m: not m.service):
        m.after_control(ctx, ran)


def after_save(tr, step: int, path) -> None:
    ctx = Ctx(step, model=tr.model, tr=tr)
    for m in tr.active:
        m.after_save(ctx, str(path))


def extra_state(active) -> dict:
    return {m.name: m.extra_state() for m in active}


def load_extra_state(active, state: dict) -> None:
    """A module the checkpoint lacks (switched on at resume) keeps its fresh state."""
    for m in active:
        if m.name in state:
            m.load_extra_state(state[m.name])
