# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Run a benchmark: every scene and seed of the chosen datasets (`configs/datasets.yaml`), each through the whole
chain of the method, and the table of their scores.

    python -m scripts.benchmark --datasets D[,D...] --out OUT
        [--scenes S[,S...] | --subset fast|quick | --smoke] [--gpus 0,1,...] [--dry-run] [--train-flag FLAG ...]
    python -m scripts.benchmark ... --list              # the runs, one per line, with their index
    python -m scripts.benchmark ... --task-index I      # only run I: one task of a cluster job array
    python -m scripts.benchmark ... --report            # OUT/report.csv and each dataset's mean scores
    python -m scripts.benchmark ... --paper             # also the paper's evaluation of each mesh (`evaluate main`)

One run is one (dataset, scene, seed) of the recipe, in `OUT/<dataset>/recipe/<scene>_s<seed>/`. Its chain:
- train: Shape of Motion `--stage all`; Dynamic 3D Gaussians: the tracker (`--stage init`, in
  `OUT/<dataset>/init/recipe/<scene>_s<seed>/`), then the fit from it;
- evaluate (the Gaussians on the dataset's protocol), texture + evaluate of the live mesh;
- per mesh of the recipe's `post` (`tqslim`): extract, texture, evaluate;
- with `--paper`, per mesh on the scenes of the paper's protocol (`configs/protocols/paper/`): `evaluate main`, the
  paper's main-table evaluation (`eval/paper_main_<mesh>.json`; Panoptic needs its held-out masks first,
  `python -m scripts.data.panoptic_masks SCENE`).
Each step that succeeds leaves `<run>/.bench/<step>` and is skipped from then on, so rerunning the same command resumes
every run where it stopped (training resumes from its checkpoint). A failed step stops its run's chain, the other runs
go on, and the command exits 1. Each step's output goes to `<run>/logs/bench_<step>.log`.

`--report` also averages the paper's columns (`eval/paper_main_<mesh>.json`) over each paper table's scene set
(`PAPER_SETS`): Kubric over exactly the 56 scenes of kubric56.json, iPhone over its five paper scenes (the full-frame
cells without paper-windmill), NVIDIA over its seven (the masked cells without Skating), Panoptic over its six; a mean
over fewer scenes says so (n/N).

`--smoke` is each dataset's smoke test instead (its smoke scenes with a short schedule, `configs/datasets.yaml`): the
whole chain in minutes, to check an install. A subset or the smoke test with a schedule of its own trains with the
resolved settings passed explicitly (`scripts.train --no-recipe FLAG ...`, as `--dry-run` shows). `--train-flag`
adds a flag to every training command: an ablation is the recipe plus its flags.

`--gpus` runs that many runs at once on this machine, one per GPU. On a cluster, `--list` counts the runs and
`--task-index I` runs one of them, e.g. with Slurm:
`sbatch --array=0-$((N - 1)) --gpus=1 --wrap "python -m scripts.benchmark ... --task-index \\$SLURM_ARRAY_TASK_ID"`.
"""

from __future__ import annotations

import argparse
import csv
try:
    import fcntl  # Linux/macOS: the shared-tracker lock below
except ImportError:  # Windows has no fcntl
    fcntl = None
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from dynamic_shells.plugin import recipe as R

#: The scores the report keeps, by file: (column, path in the JSON); a column a dataset never has is left out.
GAUSS_COLS = [("psnr", "nvs.@headline.aggregate.psnr"), ("ssim", "nvs.@headline.aggregate.ssim"),
              ("lpips", "nvs.@headline.aggregate.lpips"), ("track_epe", "tracking.epe"),
              ("track_pck5cm", "tracking.pck_5cm"), ("track_avg_pck", "tracking.avg_pck")]
MESH_COLS = [("depth_absrel", "gt.depth_absrel"), ("normal_deg", "gt.normal_mean_deg"),
             ("psnr_eval", "appearance.eval.psnr"), ("lpips_eval", "appearance.eval.lpips"),
             ("psnr_train", "appearance.train.psnr"), ("track_epe", "tracking.epe"),
             ("smooth", "shape.smooth_mean"), ("faces", "size.faces")]
#: The paper's columns, from eval/paper_main_<mesh>.json's `table` (`scripts.evaluate main`): (column, path).
PAPER_COLS = [*[(f"{t}_{m}_{c}", f"table.mesh_tex_{t}.{c}.{m}") for t in ("fixed", "frame") for c in ("full", "masked")
                for m in ("psnr", "ssim", "lpips")],
              ("depth_absrel", "table.depth_absrel"), ("normal_deg", "table.normal_mean_deg"),
              ("normal_med_deg", "table.normal_med_deg"), ("track_epe", "table.epe"), ("track_aj", "table.aj"),
              ("track_pck5cm", "table.pck_5cm"), ("track_avg_pck", "table.avg_pck"), ("roughness", "table.roughness"),
              ("topology_changes", "table.topology_changes"), ("component_changes", "table.component_changes")]
PAPER_DATASETS = {"iphone": "iphone", "nvidia": "nvidia", "panoptic": "panoptic", "movif": "movif",
                  "movif_gtd": "movif"}
_IPHONE5 = ["apple", "block", "paper-windmill", "spin", "teddy"]
_NVIDIA7 = ["Skating", "Balloon1", "Balloon2", "Jumping", "Playground", "Truck", "Umbrella"]


def paper_sets(dataset: str) -> dict | None:
    """The scenes the paper's tables average a dataset's columns over: {"all": [...], and "full" / "masked" where the
    full-frame or masked cells use a smaller shared set}, the sets every row of those tables has."""
    from dynamic_shells.eval import protocol

    d = PAPER_DATASETS.get(dataset)
    if d == "movif":
        return {"all": [str(s) for s in protocol.load("kubric56")["scenes"]]}
    return {"iphone": {"all": _IPHONE5, "full": [s for s in _IPHONE5 if s != "paper-windmill"]},
            "nvidia": {"all": _NVIDIA7, "masked": [s for s in _NVIDIA7 if s != "Skating"]},
            "panoptic": {"all": ["basketball", "boxes", "football", "juggle", "softball", "tennis"]}}.get(d)


def in_protocol(run) -> bool:
    """The paper's protocol has views for this run's scene."""
    from dynamic_shells.eval import protocol

    d = PAPER_DATASETS.get(run.dataset)
    return d is not None and (protocol.PROTOCOL_DIR / "views" / d / f"{run.scene}.json").is_file()


@dataclass
class Run:
    dataset: str
    scene: str
    seed: int
    upstream: str
    path: Path
    tracker: str | None = None  # D3DGS: the recipe's tracker
    tracker_path: Path | None = None
    post: list[str] = field(default_factory=list)
    flags: dict | None = None  # {stage: resolved flags} when a schedule overrides the recipe's (subset, smoke)

    @property
    def label(self) -> str:
        return f"{self.dataset}/{self.scene}_s{self.seed}"


def plan(args) -> tuple[list[Run], list[str]]:
    """The runs of the selection, in a fixed order (dataset, scene, seed); and the datasets skipped, with why."""
    sets, runs, skipped = R.datasets(), [], []
    for d in args.datasets:
        if d not in sets:
            sys.exit(f"dataset {d!r}: one of {', '.join(sets)} (configs/datasets.yaml)")
        ds = sets[d]
        up = ds["upstreams"][0]
        scenes, seeds, tier, schedule = [str(s) for s in ds["scenes"]], ds["seeds"], "bench", None
        if args.subset:
            sub = (ds.get("subsets") or {}).get(args.subset)
            if not sub:
                skipped.append(f"{d}: no subset {args.subset!r}")
                continue
            scenes, schedule = [str(s) for s in sub["scenes"]], sub.get("schedule") or None
        if args.smoke:
            scenes, seeds, tier = [str(s) for s in ds["smoke"]["scenes"]], ds["smoke"]["seeds"], "smoke"
        if args.scenes:
            scenes = [s for s in scenes if s in args.scenes]
        stages = ("all",) if up == "som" else ("init", "fit")
        res = R.resolve(up, stages[-1], tier=tier, dataset=d, overrides=schedule)
        if res.skip:
            skipped.append(f"{d}: {res.skip}")
            continue
        flags = None
        if tier != "bench" or schedule:
            flags = {st: R.resolve(up, st, tier=tier, dataset=d, overrides=schedule).flags for st in stages}
        own = set(R.scene_flags(d))  # raises on a key that is no scene of the dataset
        for scene in scenes:
            sflags = flags  # train resolves the recipe itself (with the scene) when there are none
            if flags is not None and scene in own:  # this scene's own flags (configs/datasets.yaml)
                sflags = {st: R.resolve(up, st, tier=tier, dataset=d, overrides=schedule, scene=scene).flags
                          for st in stages}
            for seed in seeds:
                run = Run(d, scene, int(seed), up, args.out / d / R.NAME / f"{scene}_s{seed}", post=res.post,
                          flags=sflags)
                if up == "d3dgs":
                    run.tracker = res.init
                    run.tracker_path = args.out / d / "init" / res.init / f"{scene}_s{seed}"
                runs.append(run)
    return runs, skipped


def steps(run: Run, train_flags: list[str], paper: bool = False) -> list[tuple[str, Path, list[str]]]:
    """(step, the directory whose .bench/ holds its marker, python -m argv) in chain order."""
    base = ["--dataset", run.dataset, "--scene", run.scene, "--seed", str(run.seed)]

    def settings(stage):  # the recipe by default; the resolved flags (named the recipe) when a schedule overrides it
        if run.flags is None:
            return list(train_flags)
        return ["--name", R.NAME, "--no-recipe", *run.flags[stage], *train_flags]

    p = str(run.path)
    out = []
    if run.upstream == "som":
        out.append(("train", run.path, ["scripts.train", "--upstream", "som", *base, "--work-dir", p, "--stage",
                                        "all", *settings("all")]))
    else:
        t = str(run.tracker_path)
        out.append(("tracker", run.tracker_path, ["scripts.train", "--upstream", "d3dgs", *base, "--work-dir", t,
                                                  "--stage", "init", *settings("init")]))
        out.append(("train", run.path, ["scripts.train", "--upstream", "d3dgs", *base, "--work-dir", p, "--stage",
                                        "fit", "--init", t, *settings("fit")]))
    out.append(("evaluate", run.path, ["scripts.evaluate", p]))
    for m in ["live", *run.post]:
        if m != "live":
            out.append((f"extract_{m}", run.path, ["scripts.extract", p, m]))
        out.append((f"texture_{m}", run.path, ["scripts.texture", p, m]))
        out.append((f"evaluate_{m}", run.path, ["scripts.evaluate", p, "--mesh", m]))
    if paper and in_protocol(run):
        out += [(f"paper_main_{m}", run.path, ["scripts.evaluate", "main", p, "--mesh", m]) for m in ["live", *run.post]]
    return out


def say(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_chain(run: Run, train_flags: list[str], gpu: str | None, dry: bool, paper: bool = False) -> bool:
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    for name, where, argv in steps(run, train_flags, paper):
        marker = where / ".bench" / name
        if marker.exists():
            continue
        cmd = [sys.executable, "-m", *argv]
        if dry:
            print(" ".join(cmd))
            continue
        say(f"{run.label}: {name}{f' (GPU {gpu})' if gpu is not None else ''}")
        (where / "logs").mkdir(parents=True, exist_ok=True)
        lock = open(where.parent / f".{where.name}.lock", "w") if name == "tracker" and fcntl else None
        try:
            if lock:  # runs sharing a tracker train it once: the others wait here, then find its marker
                fcntl.flock(lock, fcntl.LOCK_EX)
                if marker.exists():
                    continue
            with open(where / "logs" / f"bench_{name}.log", "a") as log:
                log.write(f"=== {time.strftime('%F %T')} {' '.join(cmd)}\n")
                log.flush()
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        finally:
            if lock:
                lock.close()
        if rc != 0:
            say(f"{run.label}: {name} FAILED (exit {rc}; {where / 'logs' / f'bench_{name}.log'})")
            return False
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(time.strftime("%F %T") + "\n")
    if not dry:
        say(f"{run.label}: done")
    return True


def run_all(runs: list[Run], train_flags: list[str], gpus: list[str] | None, dry: bool, paper: bool = False) -> int:
    if not gpus or dry:
        failed = [r.label for r in runs if not run_chain(r, train_flags, gpus[0] if gpus else None, dry, paper)]
    else:
        todo, failed, free = list(runs), [], queue.Queue()
        for g in gpus:
            free.put(g)
        lock = threading.Lock()

        def worker():
            while True:
                with lock:
                    if not todo:
                        return
                    r = todo.pop(0)
                g = free.get()
                try:
                    if not run_chain(r, train_flags, g, dry, paper):
                        with lock:
                            failed.append(r.label)
                finally:
                    free.put(g)

        threads = [threading.Thread(target=worker) for _ in gpus]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    if failed and not dry:
        say(f"{len(failed)} of {len(runs)} runs failed: {', '.join(failed)}")
    return 1 if failed else 0


def lookup(doc: dict, path: str):
    cur = doc
    for k in path.split("."):
        if k == "@headline":
            k = (cur or {}).get("headline")
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur if isinstance(cur, (int, float)) and not isinstance(cur, bool) else None


def report(runs: list[Run], out: Path) -> int:
    """OUT/report.csv (one line per run) and each dataset's means over its finished scenes."""
    meshes = sorted({m for r in runs for m in ["live", *r.post]}, key=lambda m: (m != "live", m))
    cols = [(f"gauss.{c}", "gauss.json", p) for c, p in GAUSS_COLS] + \
           [(f"{m}.{c}", f"mesh_{m}.json", p) for m in meshes for c, p in MESH_COLS] + \
           [(f"paper_{m}.{c}", f"paper_main_{m}.json", p) for m in meshes for c, p in PAPER_COLS]
    rows = []
    for r in runs:
        docs = {}
        for _, f, _ in cols:
            if f not in docs:
                try:
                    docs[f] = json.loads((r.path / "eval" / f).read_text())
                except (OSError, ValueError):
                    docs[f] = None
        rows.append({"dataset": r.dataset, "scene": r.scene, "seed": r.seed,
                     **{c: (lookup(docs[f], p) if docs[f] else None) for c, f, p in cols}})
    used = [c for c, _, _ in cols if any(x[c] is not None for x in rows)]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "scene", "seed", *used])
        w.writeheader()
        for x in rows:
            w.writerow({k: x[k] for k in ["dataset", "scene", "seed", *used]})
    print(f"{out / 'report.csv'}: {len(rows)} runs")
    for d in dict.fromkeys(x["dataset"] for x in rows):
        group = [x for x in rows if x["dataset"] == d]
        have = [c for c in used if any(x[c] is not None for x in group) and not c.startswith("paper_")]
        done = sum(x[have[0]] is not None for x in group) if have else 0
        print(f"\n{d}: {done} of {len(group)} scenes scored")
        if not have:
            continue
        print("| " + " | ".join(have) + " |\n|" + "---|" * len(have))
        means = []
        for c in have:
            v = [x[c] for x in group if x[c] is not None]
            means.append(f"{math.fsum(v) / len(v):.4g}" + ("" if len(v) == len(group) else f" ({len(v)})"))
        print("| " + " | ".join(means) + " |")
    paper_report(rows, [c for c in used if c.startswith("paper_")])
    return 0


def paper_report(rows: list[dict], cols: list[str]) -> None:
    """Each dataset's paper columns averaged over its table's scene set (`paper_sets`), with n/N when scenes are
    missing; Kubric's must be all 56."""
    for d in dict.fromkeys(x["dataset"] for x in rows):
        sets = paper_sets(d)
        have = [c for c in cols if any(x[c] is not None for x in rows if x["dataset"] == d)]
        if not sets or not have:
            continue
        print(f"\n{d}: the paper's tables")
        out = []
        for c in have:
            kind = c.rsplit("_", 1)[-1] if c.endswith(("_full", "_masked")) else "all"
            want = set(sets.get(kind, sets["all"]))
            v = [x[c] for x in rows if x["dataset"] == d and x["scene"] in want and x[c] is not None]
            mean = f"{math.fsum(v) / len(v):.4g}" if v else "-"
            out.append((c, mean if len(v) == len(want) else f"{mean} ({len(v)}/{len(want)})"))
        print("| " + " | ".join(c for c, _ in out) + " |\n|" + "---|" * len(out))
        print("| " + " | ".join(m for _, m in out) + " |")
        if PAPER_DATASETS.get(d) == "movif" and any("(" in m for _, m in out):
            print("  kubric56: some cells average fewer than the 56 scenes of kubric56.json")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("--datasets", required=True, type=lambda s: s.split(","), help="configs/datasets.yaml names")
    p.add_argument("--out", required=True, type=Path, help="the benchmark's root directory")
    p.add_argument("--scenes", type=lambda s: s.split(","), help="only these scenes")
    p.add_argument("--subset", help="a datasets.yaml subset (fast, quick)")
    p.add_argument("--smoke", action="store_true", help="each dataset's smoke test: its smoke scenes, short schedule")
    p.add_argument("--gpus", type=lambda s: s.split(","), help="GPU ids: that many runs at once, one per GPU")
    p.add_argument("--train-flag", action="append", default=[], metavar="FLAG",
                   help="a flag added to every training command (repeat it), e.g. --train-flag=--core.trainer.low-memory")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--list", action="store_true", help="print the runs with their index; run nothing")
    g.add_argument("--task-index", type=int, help="run only the run of this index (see --list)")
    g.add_argument("--report", action="store_true", help="write OUT/report.csv and print the means; run nothing")
    p.add_argument("--dry-run", action="store_true", help="print the commands still to run; run nothing")
    p.add_argument("--paper", action="store_true",
                   help="also the paper's evaluation of each mesh on the protocol's scenes (scripts.evaluate main)")
    a = p.parse_args(argv)
    runs, skipped = plan(a)
    for s in skipped:
        print(f"skipped {s}", file=sys.stderr)
    if a.list:
        for i, r in enumerate(runs):
            print(f"{i}\t{r.label}\t{r.path}")
        return 0
    if a.report:
        return report(runs, a.out)
    if a.task_index is not None:
        if not 0 <= a.task_index < len(runs):
            sys.exit(f"--task-index {a.task_index}: the selection has {len(runs)} runs (0-{len(runs) - 1})")
        runs = [runs[a.task_index]]
    if not runs:
        sys.exit("no run in the selection")
    return run_all(runs, a.train_flag, a.gpus, a.dry_run, a.paper)


if __name__ == "__main__":
    raise SystemExit(main())
