# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Load a run directory: its cfg.yaml and a checkpoint, with the modules the cfg activates."""

from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import NamedTuple

import torch
import yaml

from dynamic_shells.plugin import config as plugin_config, module
from som_wrapper.config import config_class
from som_wrapper.data import data_config_from_train_cfg, data_subcommand
from som_wrapper.scene_model import ShellSceneModel


class Run(NamedTuple):
    cfg: object
    raw: dict  # cfg.yaml as a dict
    model: ShellSceneModel
    ckpt: dict
    path: Path
    active: list  # module instances, holding whatever `_extra_state` restored


def build_dataclass(cls, d):
    """Dataclass `cls` from the nested dict `d`; absent keys keep their defaults."""
    return cls(**{f.name: build_dataclass(f.type, d.get(f.name) or {}) if is_dataclass(f.type) else d[f.name]
                  for f in fields(cls) if is_dataclass(f.type) or f.name in d})


def read_cfg(run_dir) -> dict:
    """A SoM run's cfg.yaml, with recorded settings that are not current options dropped
    (`plugin.config.drop_retired`, which refuses a run whose recorded behaviour the current code does not reproduce);
    another upstream's run (its `upstream:` key) is refused here, before anything reads it as SoM's."""
    raw = yaml.safe_load((Path(run_dir) / "cfg.yaml").read_text())
    if (up := raw.get("upstream", "som")) != "som":
        raise ValueError(f"{run_dir} is a {up} run, and this reads SoM runs only"
                         + " (`scripts._upstreams.wrapper(upstream)` reads either)")
    return plugin_config.drop_retired(raw, module.discover(), "som", str(run_dir))


def build_cfg(d: dict, modules=None):
    """The typed `ShellsTrainConfig` of a cfg.yaml dict (settings that are not current options dropped, as
    `read_cfg`)."""
    modules = module.discover() if modules is None else modules
    d = plugin_config.drop_retired(d, modules, "som")
    d = {**d, "data": data_config_from_train_cfg(d)}
    d["data_subcommand"] = data_subcommand(d["data"])
    return build_dataclass(config_class(modules), d)


def load_model(cfg, ckpt, device, modules=None):
    """-> `(model, active module instances)`. Module opts (tau, mip, ...) come from `cfg`,
    overridden by the ckpt's `_extra_state` when it has one; `alloc` then attaches them."""
    active = [m(m.cfg_of(cfg)) for m in module.activate(cfg, modules)]
    model = ShellSceneModel.bind(active).from_state_dict(ckpt["model"])
    model.use_2dgs = cfg.use_2dgs
    model = model.to(device)
    for m in active:
        m.alloc(model)
    return model, active


def load_run(run_dir, step="last", device=None, modules=None) -> Run:
    """`run_dir/checkpoints/<step>.ckpt` loaded with the modules its cfg.yaml activates."""
    modules = module.discover() if modules is None else modules
    path = Path(run_dir)
    raw = read_cfg(path)
    cfg = build_cfg(raw, modules)
    ckpt = torch.load(path / "checkpoints" / f"{step}.ckpt", map_location="cpu", weights_only=False)
    model, active = load_model(cfg, ckpt, device or ("cuda" if torch.cuda.is_available() else "cpu"),
                               modules)
    return Run(cfg, raw, model, ckpt, path, active)
