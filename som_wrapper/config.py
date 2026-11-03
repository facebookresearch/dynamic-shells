# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""`ShellsTrainConfig`: upstream `TrainConfig` plus one group per module group, module lrs, and the run's
identity (`META`, set by `som_wrapper.api` from `scripts/train.py`'s options)."""

from dataclasses import field, fields, make_dataclass

import tyro
from flow3d.configs import BGLRConfig, FGLRConfig, SceneLRConfig

from dynamic_shells.plugin import config as plugin_config, module
from som_wrapper import som
from som_wrapper.data import data_subcommand

TrainConfig = som.load_script("run_training").TrainConfig

#: Keys that may differ from the recorded `cfg.yaml` when resuming: schedules a relaunch may extend,
#: display settings, and the paths (a job trains a node-local copy; the identity is `META`).
RESUME_ALLOW = {"num_epochs", "port", "vis_debug", "validate_every", "save_videos_every", "core.trainer.low_memory",
                "num_dl_workers", "work_dir", "data.data_dir"}
#: ...and, for the init stage, the fit loop's frozen-shell schedule, which the init never reaches.
INIT_ALLOW = {"core.trainer.freeze_shell_after", "core.trainer.frozen_scale"}
#: The run's identity, recorded at the top level of cfg.yaml (`dynamic_shells/core/runmeta.py`): no flags,
#: `scripts/train.py`'s options. `seed` repeats `--core.trainer.seed`.
META = (("upstream", str, "som"), ("dataset", str, ""), ("scene", str, ""), ("seed", int, 42),
        ("stage", str, "all"), ("init", str | None, None), ("row", str | None, None))


def lr_config(modules) -> type:
    """`ShellsSceneLRConfig`: the upstream fields plus every registered module's `lrs`."""
    bases = {"fg": FGLRConfig, "bg": BGLRConfig}
    extra = {p: {} for p in bases}
    for m in modules:
        for key, lr in m.lrs.items():
            part, name = key.split(".")
            if name in extra[part] or name in {f.name for f in fields(bases[part])}:
                raise ValueError(f"{m.name}: lr {key} is already declared")
            extra[part][name] = lr
    types = {f.name: f.type for f in fields(SceneLRConfig)}
    for p, base in bases.items():
        types[p] = make_dataclass(f"Shells{base.__name__}",
                                  [(n, float, field(default=v)) for n, v in extra[p].items()],
                                  bases=(base,))
    return make_dataclass("ShellsSceneLRConfig",
                          [(n, t, field(default_factory=t)) for n, t in types.items()],
                          bases=(SceneLRConfig,))


def config_class(modules=None) -> type:
    modules = module.discover() if modules is None else modules
    groups = plugin_config.groups(modules)
    lr = lr_config(modules)
    return make_dataclass("ShellsTrainConfig",
                          [("lr", lr, field(default_factory=lr)), *groups,
                           ("data_subcommand", tyro.conf.Suppress[str], field(default="")),
                           *((n, tyro.conf.Suppress[t], field(default=d)) for n, t, d in META)],
                          bases=(TrainConfig,), kw_only=True)


def build_config(args=None, modules=None):
    """Parse `args` (default `sys.argv`) and run every registry check; returns the cfg."""
    modules = module.discover() if modules is None else modules
    cfg = tyro.cli(config_class(modules), args=args)
    cfg.data_subcommand = data_subcommand(cfg.data)
    plugin_config.check_switches(cfg, modules)
    return cfg


def check_resume(recorded, cfg):
    """Refuse to resume `recorded` (the run's `cfg.yaml`) if `cfg` differs outside `RESUME_ALLOW` (and `INIT_ALLOW`
    for the init stage)."""
    allow = RESUME_ALLOW | (INIT_ALLOW if cfg.stage == "init" else set())
    plugin_config.check_resume(recorded, cfg, allow, {f.name for f in fields(TrainConfig)} - {"lr"}, "som")
