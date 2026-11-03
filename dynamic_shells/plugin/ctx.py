# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Per-step context handed to module hooks."""

from collections import defaultdict
from contextlib import ExitStack, contextmanager
from functools import partial

import torch
from torch.utils.checkpoint import checkpoint

#: Factories of (forward, recompute) context-manager pairs that every recompute region also enters, one new pair
#: per region: `shared/modules.py` adds `shared.frozen.region`, the selections both runs of a region must share.
REGION_CONTEXTS: list = []


@contextmanager
def _all(cms):
    with ExitStack() as stack:
        for cm in cms:
            stack.enter_context(cm)
        yield


class Ctx:
    """One training step: `step` plus the attributes the driver and the modules attach.

    The driver is the wrapper's training loop (`som_wrapper.trainer.ShellsTrainer`; D3DGS's tracker
    and refine through `plugin/hooks.py`). It makes a new one for the step hooks (`pre_step`, the
    step-stage `loss`), another after the loss for the control round (carrying `batch` and `loss`),
    and one for `after_save`. `plugin/contract.py` has what `model`, `tr` and `batch` provide; readers:
    grep `ctx.<attr>`.

    | attribute | written by |
    |---|---|
    | `model`, `tr`, `batch` | the driver (`batch` not in `after_save`) |
    | `rendered` | the driver: the step's render of each batch item, in order |
    | `rendered_all` | the driver: the same renders batched (SoM's track terms; D3DGS's one render) |
    | `loss` | the driver: the detached total, after the loss and in the control round |
    | `geo_inputs` | `shared/step.step_inputs`, once per step |
    | `tracks_shift` | `tracks.half_pixel` (SoM) |
    | `pivot_graph` | `shared.pivot_graph` |
    | `mesh` | `milo` |
    """

    def __init__(self, step: int = 0, **kw):
        self.step = step
        self.__dict__.update(kw)
        self._stats = defaultdict(list)
        self._quiet = 0

    def stat(self, key: str, value):
        """Record one value; `flush` logs the mean over every value recorded this step. A tensor is read at
        `flush`, all at once, not here: reading one waits for the GPU. Nothing while `recompute` runs a region
        again in the backward: its values were recorded in the forward."""
        if not self._quiet:
            self._stats[key].append(value.detach().clone() if isinstance(value, torch.Tensor) else float(value))

    def stats(self, name: str, d: dict, strip: str = ""):
        """`stat` every item of `d` as `ds/{name}/{key without the prefix strip}`."""
        for key, v in d.items():
            self.stat(f"ds/{name}/{key.removeprefix(strip)}", v)

    def view_mean(self, name: str, ids, view_loss, strip: str = ""):
        """Mean of `view_loss(i)[0]` over `ids`, in order, each view a `recompute` region; each view's stats (its
        last item) go to `stats`."""
        total = 0.0
        for i in ids.tolist():
            view, *_, d = self.recompute(partial(view_loss, i))
            total = total + view / len(ids)
            self.stats(name, d, strip)
        return total

    def recompute(self, fn):
        """`fn()`. With `--core.trainer.low-memory` the tensors its backward needs are dropped after the forward,
        and `fn` runs again in the backward to rebuild them (`torch.utils.checkpoint`, with the RNG state of the
        forward): the same values, for less GPU memory and one more forward of `fn`. `fn` must not leave state
        that another region reads (compute it before the regions), and a selection in it that sets a tensor's size
        goes through `shared.frozen`."""
        if not low_memory(self):
            return fn()
        anchor = torch.empty(0, device="cuda" if torch.cuda.is_available() else "cpu")  # whose RNG to restore
        pairs = [f() for f in REGION_CONTEXTS]
        forward, again = [p[0] for p in pairs], [p[1] for p in pairs]
        return checkpoint(lambda _: fn(), anchor, use_reentrant=False,
                          context_fn=lambda: (_all(forward), _all([*again, self._quieted()])))

    @contextmanager
    def _quieted(self):
        self._quiet += 1
        try:
            yield
        finally:
            self._quiet -= 1

    def flush(self) -> dict[str, float]:
        tensors = [v for vs in self._stats.values() for v in vs if isinstance(v, torch.Tensor)]
        host = {}
        for dev in {v.device for v in tensors}:  # one read per device: `float(v)` of each, as float64
            on = [v for v in tensors if v.device == dev]
            host.update(zip(map(id, on), torch.stack([v.reshape(()).double() for v in on]).tolist()))
        out = {k: sum(host[id(x)] if isinstance(x, torch.Tensor) else x for x in v) / len(v)
               for k, v in self._stats.items()}
        self._stats.clear()
        return out


def trainer_member(ctx, name: str, default):
    """An optional trainer member (`contract.py`: `shell_frozen`, `first_module_step`), else `default`, also
    where the step context carries no trainer."""
    return getattr(getattr(ctx, "tr", None), name, default)


def low_memory(ctx) -> bool:
    """`--core.trainer.low-memory` of the run that `ctx` (a step context, or the trainer itself) steps; False
    without a trainer config."""
    tr = getattr(ctx, "tr", ctx)
    core = getattr(getattr(tr, "cfg", None), "core", None)
    return bool(getattr(getattr(core, "trainer", None), "low_memory", False))
