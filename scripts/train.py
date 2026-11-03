# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""`python -m scripts.train --upstream som|d3dgs --dataset NAME [--scene S] --work-dir RUN
                          --stage init|fit|all [--init INIT_RUN] [--seed N] [--data-dir D]
                          [--config C | --no-recipe] [--name NAME] [--dry-run] [FLAG ...]`

The training entry point of either upstream (`scripts/_upstreams.py`; the bodies are each wrapper's `api.py`):
- `init`: SoM's initialisation from the tracks, or the D3DGS tracker;
- `fit --init INIT_RUN`: SoM's training warm-started from that init, or the D3DGS joint fit of that tracker;
- `all`: SoM's init and fit in one run.

The flags come from the recipe, `configs/recipe.yaml` (`dynamic_shells/plugin/recipe.py`), resolved with the
dataset's `data_flags` and the scene's `scene_flags` (`configs/datasets.yaml`); `--config C` puts another recipe file,
sectioned as `configs/recipe.yaml`, in its place and resolves it the same way; `--no-recipe` takes none (every module
off but FLAG ...). FLAG ... (module flags and the upstream's own) come last and win: an ablation is the recipe plus
its flags. `--dry-run` prints the resolved flags and exits. `--dataset` is one the upstream reads (its `DATASETS`),
checked against the data on disk, never detected. `--data-dir` defaults to the scene's dir in
`configs/datasets.yaml`, `--scene` to the data dir's name. `--seed` sets `--core.trainer.seed`; a fit's defaults to
its init's.

RUN/cfg.yaml records `upstream, dataset, scene, seed, stage, init, row` (`row`: `--name`, the run's name, if given;
`dynamic_shells/core/runmeta.py`), then the resolved config. Rerunning a command resumes its run: changed flags are
refused (paths may change), and a finished run is left alone.
"""

import argparse
import os
import sys
from pathlib import Path

if "--core.trainer.low-memory" in sys.argv[1:] and sys.platform.startswith("linux"):
    # The low-memory backward frees and rebuilds differently sized buffers at every step; expandable segments keep
    # PyTorch's allocator from fragmenting the GPU (several GiB on the largest scenes). Read when CUDA starts: set here.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from dynamic_shells.core import runmeta
from dynamic_shells.plugin import recipe
from scripts._upstreams import UPSTREAMS, wrapper

STAGES = ("init", "fit", "all")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m scripts.train", description=__doc__, allow_abbrev=False,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--upstream", required=True, choices=UPSTREAMS)
    p.add_argument("--dataset", required=True)
    p.add_argument("--scene")
    p.add_argument("--work-dir", required=True)
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--init", help="the init run a fit starts from")
    p.add_argument("--seed", type=int)
    p.add_argument("--data-dir")
    p.add_argument("--name", help="the run's name, recorded in cfg.yaml (`row`)")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--config", help="another recipe file, sectioned as configs/recipe.yaml")
    src.add_argument("--no-recipe", action="store_true", help="no recipe: FLAG ... alone")
    p.add_argument("--dry-run", action="store_true", help="print the resolved flags and exit")
    return p


def data_flags(dataset: str) -> list[str]:
    """The dataset's `data_flags` in `configs/datasets.yaml`, if any."""
    flags = (recipe.datasets().get(dataset) or {}).get("data_flags") or []
    return flags.split() if isinstance(flags, str) else [str(f) for f in flags]


def recipe_flags(a, scene: str) -> list[str]:
    """The recipe's (or `--config`'s) canonical flags for this run's upstream, stage and scene."""
    if a.no_recipe:
        return data_flags(a.dataset)
    known = a.dataset in recipe.datasets()
    res = recipe.resolve(a.upstream, a.stage, dataset=a.dataset if known else None, scene=scene if known else None,
                         config=a.config)
    if res.skip:
        raise ValueError(f"{a.config or 'the recipe'}: {res.skip}")
    return res.flags if known else [*data_flags(a.dataset), *res.flags]


def parse(argv):
    """-> `(the upstream's api, its flags, the run's identity and paths, dry run)`."""
    p = parser()
    a, flags = p.parse_known_args(argv)
    up = wrapper(a.upstream)
    if a.dataset not in up.DATASETS:
        p.error(f"--upstream {a.upstream} reads {', '.join(up.DATASETS)}, not --dataset {a.dataset}")
    if (a.stage == "fit") != bool(a.init):
        p.error("--init INIT_RUN goes with --stage fit, and only with it")
    data_dir = a.data_dir
    if data_dir is None:
        if a.scene is None:
            p.error("--data-dir, or --scene of a dataset in configs/datasets.yaml")
        data_dir = recipe.scene_dir(a.dataset, a.scene)
    scene = a.scene or Path(data_dir).name
    try:
        resolved = recipe_flags(a, scene)
    except ValueError as e:
        p.error(str(e))
    if not a.dry_run:
        up.check_data(a.dataset, data_dir)
    init = str(Path(a.init).absolute()) if a.init else None
    seed = a.seed if a.seed is not None or not init else runmeta.read_meta(init)["seed"]
    meta = {"upstream": a.upstream, "dataset": a.dataset, "scene": scene, "seed": seed,
            "stage": a.stage, "init": init, "row": a.name, "work_dir": a.work_dir, "data_dir": str(data_dir)}
    return up, [*resolved, *flags], meta, a.dry_run


def main(argv=None) -> int:
    up, flags, meta, dry = parse(list(sys.argv[1:] if argv is None else argv))
    if dry:
        print(" ".join(flags))
        return 0
    return up.train(flags, meta)


if __name__ == "__main__":
    sys.exit(main())
