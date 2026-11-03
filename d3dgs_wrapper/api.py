# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Dynamic 3D Gaussians' training API (`scripts/train.py --upstream d3dgs`, through `scripts/_upstreams.py`), in
their run layout `RUN = <root>/<exp>/<scene>/`:
- `init`, their tracker re-stated with our hook points (`track.py`): stock D3DGS with every module off; with
  the recipe's tracker section, our step terms once frame 0's density control is over. RUN gets their
  `params.npz` (with modules, plus ours and milo's `meshes/live.npz`), `checkpoints/last.ckpt`, and
  `frames/` until params.npz is written.
- `fit --init TRACK`: the refine (`refine.py`) of TRACK's params.npz, every frame jointly with our modules
  (the recipe's refine section; no module, the stock refine). RUN gets their `params.npz` (plus ours:
  normals, occupancy, mip filter), `checkpoints/last.ckpt` and milo's `meshes/live.npz`.

Both record `cfg.yaml` (the run's identity, `dynamic_shells/core/runmeta.py`, then the resolved config),
`cfg.launch-N.yaml` (code sha, build stamp; the refine also its source's sha256) and the code backup
`code/<sha>/`. Rerunning the command resumes from the last checkpoint; changed flags are refused (paths
may change), and a finished run is left alone.
"""

import hashlib
import json
import random
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml
from loguru import logger as guru

from d3dgs_wrapper import refine, track
from dynamic_shells.core import launch, runmeta
from dynamic_shells.plugin import config as plugin_config, module

DATASETS = ("panoptic",)
#: The dataset's marker files.
MARKERS = ("train_meta.json", "test_meta.json")
#: Stage -> (its module, the function there that runs it).
STAGES = {"init": (track, "track"), "fit": (refine, "refine")}
#: A D3DGS run's code, besides the method's (`launch.METHOD`): its wrapper, the entry points, the recipes
#: and its patch; recorded (`code_sha`) and backed up, never compared.
CODE = ("d3dgs_wrapper", "scripts", "configs", "third_party/patches/dynamic-3d-gaussians-*.patch")
NOT_CODE = ("scripts/install.*",)
#: Keys that may differ from the recorded `cfg.yaml` when resuming: the paths (a job trains a node-local
#: copy; the identity is checked apart), and the `--core.trainer.*` flags the stage ignores (`resume_allow`).
RESUME_ALLOW = {"work_dir", "data_dir", "core.trainer.low_memory"}


def resume_allow(stage: str) -> set[str]:
    """`RESUME_ALLOW` plus the `--core.trainer.*` flags `stage` (init, fit) accepts and ignores (its `IGNORED`)."""
    return RESUME_ALLOW | {f"core.trainer.{f}" for f in STAGES[stage][0].IGNORED}


def code_files() -> list[Path]:
    return launch.code_files(CODE, NOT_CODE)


def code_sha() -> str:
    """The sha of the code a D3DGS run executes, which names its backup."""
    return launch.code_sha(code_files())


def check_data(dataset: str, data_dir) -> None:
    """Raise unless `data_dir` is a Panoptic scene in their layout (`MARKERS`)."""
    if dataset not in DATASETS:
        raise ValueError(f"D3DGS reads {', '.join(DATASETS)}, not {dataset!r}")
    if missing := [m for m in MARKERS if not (Path(data_dir) / m).is_file()]:
        raise ValueError(f"{data_dir} is no {dataset} scene: it lacks {', '.join(missing)}")


def finished(run: Path) -> bool:
    """Their params.npz is complete: both stages write it only after their last frame or epoch, and a write
    cut short has no zip directory. (A finished refine's checkpoints/ may have been removed.) The flags
    already matched (`check_resume`)."""
    return zipfile.is_zipfile(run / "params.npz")


def seed(s: int):
    """Every generator either stage draws from (their `get_batch`'s `random`, their split's `torch.normal`;
    the refine's sampler has its own); their `train()` seeds nothing."""
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def argv(flags, meta) -> list[str]:
    """The stage's `build_config` arguments: the paths, the seed, the tracker's params.npz for a fit, `flags`."""
    if bad := [t for t in flags if t.split("=")[0] in ("--params", "--work-dir", "--data-dir")]:
        raise ValueError(f"{bad[0]}: scripts/train.py sets it (--init, --work-dir, --data-dir)")
    out = ["--work-dir", str(meta["work_dir"]), "--data-dir", str(meta["data_dir"])]
    if meta["stage"] == "fit":
        out += ["--params", str(Path(meta["init"]) / "params.npz")]
    if meta.get("seed") is not None:
        out += ["--core.trainer.seed", str(meta["seed"])]
    return [*out, *flags]


def config(flags, meta, modules=None):
    """The stage's config, `flags` parsed; -> `(cfg, the identity cfg.yaml records first)`."""
    if meta["stage"] not in STAGES:
        raise ValueError(f"D3DGS runs stage init (the tracker) or fit (the refine), not {meta['stage']!r}")
    impl = STAGES[meta["stage"]][0]
    cfg = impl.build_config(argv(flags, meta), module.discover() if modules is None else modules)
    tag = {"upstream": "d3dgs", "dataset": meta["dataset"], "scene": meta["scene"], "seed": cfg.core.trainer.seed,
           "stage": meta["stage"], "init": meta.get("init"), "row": meta.get("row")}
    return cfg, tag


def train(argv, meta) -> int:
    """One launch of the run `meta` names (`scripts/train.py`), with module and stage flags `argv`."""
    modules = module.discover()
    cfg, tag = config(argv, meta, modules)
    stage, (impl, fn) = tag["stage"], STAGES[tag["stage"]]
    run = Path(cfg.work_dir)
    plain = json.loads(json.dumps({**tag, **asdict(cfg)}))  # tuples as lists, for safe_load
    if (run / "cfg.yaml").exists():
        with open(run / "cfg.yaml") as f:
            recorded = yaml.safe_load(f)
        if (old := runmeta.meta_of(recorded)) != tag:
            raise ValueError(f"cannot resume {run}: it is a {old['upstream']} run, stage {old['stage']}: "
                             + ", ".join(f"{k}: {old[k]!r} -> {v!r}" for k, v in tag.items() if old[k] != v))
        plugin_config.check_resume(recorded, cfg, resume_allow(stage), set(), impl.UPSTREAM, modules)
        if finished(run):
            guru.info(f"{run}: run complete; nothing to do")
            return 0
    if stage == "fit":
        check_init(Path(tag["init"]), tag)
    run.mkdir(parents=True, exist_ok=True)
    record = {"code_sha": code_sha(), "build_stamp": launch.build_stamp()}
    if stage == "fit":
        record["source_sha256"] = sha256(cfg.params)
    n = len(list(run.glob("cfg.launch-*.yaml"))) + 1
    for name, d in ((f"cfg.launch-{n}.yaml", {**record, **plain}), ("cfg.yaml", plain)):
        with open(run / name, "w") as f:
            yaml.safe_dump(d, f, default_flow_style=False, sort_keys=False)
    launch.backup(run, record["code_sha"], code_files())
    torch.autograd.set_detect_anomaly(cfg.core.trainer.detect_anomaly)
    seed(cfg.core.trainer.seed)
    getattr(impl, fn)(cfg, [m(m.cfg_of(cfg)) for m in module.activate(cfg, modules, impl.UPSTREAM)])
    return 0


def check_init(init: Path, tag: dict) -> None:
    """Refuse to refine `init` unless it is a finished tracker run of the same scene and seed."""
    theirs = runmeta.read_meta(init)
    want = {"upstream": "d3dgs", "stage": "init", "dataset": tag["dataset"], "scene": tag["scene"], "seed": tag["seed"]}
    if bad := [f"{k}: {theirs[k]!r}, not {v!r}" for k, v in want.items() if theirs[k] != v]:
        raise ValueError(f"--init {init} is no tracker run of this scene and seed: " + ", ".join(bad))
    if not finished(init):
        raise ValueError(f"--init {init}: the tracker has not finished (no complete params.npz)")


def view(run, **kw):
    """The run's `RunView` (`dynamic_shells/post/view.py`): `d3dgs_wrapper/view.py`'s."""
    from d3dgs_wrapper import view as v

    return v.load(run, **kw)
