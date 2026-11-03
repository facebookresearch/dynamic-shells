# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""What every run records at the top level of its `cfg.yaml`: `upstream, dataset, scene, seed, stage, init,
row` (`scripts/train.py`). `read_meta` reads them off any run, also from a cfg.yaml without
these keys. Yaml only: it imports no upstream."""

from pathlib import Path

import yaml

KEYS = ("upstream", "dataset", "scene", "seed", "stage", "init", "row")
#: A D3DGS stage named in a cfg without these keys, as `scripts/train.py` names it.
OLD_STAGES = {"track": "init", "refine": "fit"}
SEED = 42  # `--core.trainer.seed`'s default, for a cfg without the key


def read_meta(run) -> dict:
    """`KEYS` of run directory `run`."""
    return meta_of(yaml.safe_load((Path(run) / "cfg.yaml").read_text()) or {})


def meta_of(cfg: dict) -> dict:
    """`KEYS` of a parsed cfg.yaml. Without `dataset`, they are inferred: a SoM run (no `upstream`) is
    stage `all`, its dataset its `data_subcommand`; a D3DGS run's `track` is an init and its `refine` a fit of
    the tracker run holding its `params`."""
    if "dataset" in cfg:
        return {k: cfg.get(k) for k in KEYS}
    up, seed = cfg.get("upstream", "som"), ((cfg.get("core") or {}).get("trainer") or {}).get("seed", SEED)
    if up == "som":
        return {"upstream": up, "dataset": cfg.get("data_subcommand") or None,
                "scene": _name(cfg.get("data", {}).get("data_dir")), "seed": seed, "stage": "all",
                "init": None, "row": None}
    if up == "d3dgs":
        stage = OLD_STAGES.get(cfg.get("stage"), cfg.get("stage"))
        init = str(Path(cfg["params"]).parent) if stage == "fit" and cfg.get("params") else None
        return {"upstream": up, "dataset": "panoptic", "scene": _name(cfg.get("data_dir")), "seed": seed,
                "stage": stage, "init": init, "row": None}
    raise ValueError(f"unknown upstream {up!r} in cfg.yaml")


def _name(path) -> str | None:
    return Path(path).name if path else None
