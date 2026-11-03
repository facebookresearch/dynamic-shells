# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""`python -m scripts.frame0 --scene S --out ROOT [--recipe shells|gw] [--data-dir D] [--python GW_PYTHON]`

Panoptic frame 0: Gaussian Wrapping's fit of one scene's first frame, which the multi-view tracker starts from
(`docs/data/panoptic.md`). It writes `ROOT/<scene>/frame_0000/`, the layout the tracker's `--gw0-root ROOT` reads
(`point_cloud/iteration_30000/point_cloud.ply`); the recipe's tracker reads `panoptic-frame0` under the data root.

Two recipes, on the same Gaussian Wrapping training (30,000 iterations on frame 0's 27 training cameras, from the
dataset's `init_pt_cld.npz`, full resolution, principal point respected, per-camera exposure, at most 6M Gaussians):
- `shells` (default): the method's frame 0, with the terms every later stage trains: the isosurface loss at the
  weight and form of the dynamic fit (0.05; tau pair drawn in [0.1, 0.95], normal-corrected gap) and the mesh in the
  loop with its depth and normal losses, tet shape 0.01 and Laplacian 50. No transmittance pruning at frame 0: the
  dynamic fit prunes, as on Shape of Motion;
- `gw`: plain Gaussian Wrapping.

It runs `.build/gw-frame0/gaussian_wrapping/train.py`, Gaussian Wrapping @ f443b28 with `gw-frame0.patch`, in this
environment (both made by `bash scripts/install.sh`); the tracker runs it itself when a scene's frame 0 is
missing (`d3dgs_wrapper/gw0.py`). Seed 42 (`GW_SEED`). Rerunning resumes from the run's
checkpoint (every 15 min); a finished frame (`DONE`) is left alone. At the end only the final Gaussians, `cfg_args`,
`cameras.json`, the logs and `DONE` (recipe, command, Gaussian count, timing) are kept.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from dynamic_shells.plugin import recipe

ROOT = Path(__file__).resolve().parents[1]
GW = ROOT / ".build" / "gw-frame0" / "gaussian_wrapping"
ITERATIONS = 30000
CKPT_MINUTES = 15
SEED = 42

#: Gaussian Wrapping's training flags, as its scripts/train_and_extract_gw_ours.py runs it.
TRAIN_FLAGS = ["--rasterizer", "ours", "--log_interval", "1000", "--feature_dc_lr", "0.0013",
               "--feature_rest_lr", "0.00011", "--exposure_compensation", "--data_device", "cpu",
               "--N_max_gaussians", "6000000"]
#: What each recipe adds to them.
RECIPES = {
    "shells": ["--isosurface_consistency", "--isosurface_consistency_config", "ds",
               "--isosurface_consistency_factor", "0.05",
               "--milo", "--milo_config", "default_regular_densification", "--milo_sdf_init", "sof_vacancy",
               "--milo_shape_weight", "0.01", "--milo_laplacian_weight", "50"],
    "gw": [],
}


def frame_dir(out: Path, scene: str, frame: int = 0) -> Path:
    return Path(out) / scene / f"frame_{frame:04d}"


def train_command(data: Path, run: Path, recipe_name: str, frame: int = 0, python: str = sys.executable) -> list[str]:
    """The training command line of one frame (run from `GW`)."""
    return ([python, str(GW / "train.py")] + TRAIN_FLAGS + RECIPES[recipe_name]
            + ["-s", str(data), "-m", str(run), "-r", "1", "--respect_principal_point", "--frame", str(frame),
               "--resume_ckpt_dir", str(run / "ckpt"), "--ckpt_minutes", str(CKPT_MINUTES)])


def num_gaussians(ply: Path) -> int:
    with open(ply, "rb") as f:
        for line in f:
            if line.startswith(b"element vertex"):
                return int(line.split()[-1])
            if line.strip() == b"end_header":
                break
    raise ValueError(f"{ply}: no vertex count in the header")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", required=True, help="a Panoptic scene of configs/datasets.yaml (or the name of --data-dir)")
    p.add_argument("--out", required=True, type=Path, help="the frame-0 root (the tracker's --gw0-root)")
    p.add_argument("--recipe", choices=sorted(RECIPES), default="shells")
    p.add_argument("--data-dir", type=Path, help="the scene's data (default: its dir in configs/datasets.yaml)")
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--python", default=sys.executable, help="the Python of an environment with Gaussian Wrapping's "
                   "CUDA extensions (default: this one)")
    p.add_argument("--keep-intermediate", action="store_true", help="keep the earlier iterations' Gaussians")
    p.add_argument("--dry-run", action="store_true", help="print the command and exit")
    return p


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    data = (a.data_dir or recipe.scene_dir("panoptic", a.scene)).resolve()
    run = frame_dir(a.out, a.scene, a.frame).resolve()
    cmd = train_command(data, run, a.recipe, a.frame, a.python)
    if a.dry_run:
        print(" ".join(cmd))
        return 0
    if (run / "DONE").exists():
        print(f"{run}: DONE already")
        return 0
    if not (GW / "train.py").exists():
        sys.exit(f"no {GW}: bash scripts/install.sh")
    (run / "logs").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, GW_SEED=str(SEED), GW_MESH_RASTER="cuda", PYTHONNOUSERSITE="1", WANDB_MODE="disabled")
    # nvdiffrast's JIT plugin is the method's too (`milo/raster.py`): built with the same define, whoever builds it
    if "-DNVDR_NO_COALESCED_ATOMICS" not in env.get("NVCC_APPEND_FLAGS", "").split():
        env["NVCC_APPEND_FLAGS"] = f"-DNVDR_NO_COALESCED_ATOMICS {env.get('NVCC_APPEND_FLAGS', '')}".strip()
    t0 = time.time()
    with open(run / "logs" / "train.log", "a") as log:
        log.write(f"\n=== {time.strftime('%F %T')} {' '.join(cmd)}\n")
        log.flush()
        rc = subprocess.run(cmd, cwd=GW, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        sys.exit(f"training failed ({rc}); see {run / 'logs' / 'train.log'}")
    ply = run / "point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply"
    if not ply.exists():
        sys.exit(f"training finished without {ply}")
    shutil.rmtree(run / "ckpt", ignore_errors=True)
    if not a.keep_intermediate:
        for it in (run / "point_cloud").iterdir():
            if it.name != f"iteration_{ITERATIONS}":
                shutil.rmtree(it, ignore_errors=True)
        for f in run.glob("chkpnt*.pth"):
            f.unlink()
    done = {"scene": a.scene, "frame": a.frame, "recipe": a.recipe, "train_cmd": " ".join(cmd[1:]),
            "num_gaussians": num_gaussians(ply), "seconds": round(time.time() - t0, 1), "seed": SEED}
    (run / "DONE").write_text(json.dumps(done, indent=1) + "\n")
    print(json.dumps(done))
    return 0


if __name__ == "__main__":
    sys.exit(main())
