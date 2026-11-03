# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Score a run, whichever upstream trained it: the gaussians on the dataset's held-out views and its
tracking into RUN/eval/gauss.json, or one stored mesh into RUN/eval/mesh_<NAME>.json (`dynamic_shells/post/`).

    python -m scripts.evaluate RUN [--mesh NAME] [--frames 0,2] [--cameras 0,10] [--videos] [--out PATH]
    python -m scripts.evaluate TABLE RUN [...]      # a paper table's evaluation (`dynamic_shells/eval/`), e.g. main

`--frames` / `--cameras` subset the held-out views; `--videos` writes RUN/eval/videos/cam<id>.mp4 (GT | render).
A table subcommand (`dynamic_shells.eval.TABLES`; `python -m scripts.evaluate main --help`) scores the run on the
paper's protocol: `main` writes RUN/eval/paper_main_<mesh>.json.
Exit 3: not applicable (no such mesh), nothing written. `$DS_RUN_HOME`: the run the jsons name as `run` (a job scoring
a node-local copy of RUN sets it to the home run).
"""

import os

_OWN_CUBLAS = "CUBLAS_WORKSPACE_CONFIG" not in os.environ
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before torch initialises cuBLAS (D3DGS determinism)

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402


def _is_table(arg: str) -> bool:
    """A table subcommand: a name of `dynamic_shells.eval.TABLES` that is not a run directory here."""
    from dynamic_shells.eval import TABLES

    return arg in TABLES and not (Path(arg) / "cfg.yaml").is_file()


def _ints(s):
    return None if s is None else [int(x) for x in s.split(",") if x != ""]


def parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--data-dir", type=Path, help="the scene's data (default cfg.yaml's, else the listed scene dir)")
    p.add_argument("--mesh", help="score RUN/meshes/<NAME>.npz into eval/mesh_<NAME>.json instead")
    p.add_argument("--frames", help="comma-separated held-out frames (default every frame)")
    p.add_argument("--cameras", help="comma-separated held-out camera ids (default the protocol's)")
    p.add_argument("--videos", action="store_true", help="also write eval/videos/cam<id>.mp4: GT | render")
    p.add_argument("--gauss-near-frac", type=float,
                   help="Gaussian eval: cull camera-space z <= this x scene radius (default 0.15 on Panoptic; 0 off)")
    p.add_argument("--cam-stride", type=int, help="--mesh: every k-th train camera of a frame for the depth "
                                                  "agreement (default 1 on SoM, 9 on Panoptic)")
    p.add_argument("--bg-pose", choices=("frame0", "per-frame"),
                   help="D3DGS: pose a mesh's background at frame 0, the refined frame it was built on (default), "
                        "or per frame")
    p.add_argument("--out", type=Path, help="the json (default RUN/eval/gauss.json or RUN/eval/mesh_<NAME>.json)")
    return p.parse_args(argv)


def run_table(argv) -> None:
    """`TABLE RUN ...`: that table's module (`dynamic_shells.eval.TABLES`), given the upstream registry."""
    from dynamic_shells import eval as tables
    from dynamic_shells.post.view import EXIT_NA, NotApplicable
    from scripts._upstreams import wrapper

    if _OWN_CUBLAS:  # the paper's protocol scores under cuBLAS's default workspace
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    try:
        tables.table(argv[0]).main(argv[1:], wrapper=wrapper)
    except NotApplicable as e:
        print(f"evaluate {argv[0]}: not applicable: {e}", file=sys.stderr)
        sys.exit(EXIT_NA)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and _is_table(argv[0]):
        return run_table(argv)
    a = parse(argv)
    from dynamic_shells.core.runmeta import read_meta
    from dynamic_shells.post import evaluate, metrics
    from dynamic_shells.post.view import EXIT_NA, NotApplicable
    from scripts._upstreams import wrapper

    try:
        if a.mesh and not (a.run / "meshes" / f"{a.mesh}.npz").is_file():
            raise NotApplicable(f"no meshes/{a.mesh}.npz")
        view = wrapper(read_meta(a.run)["upstream"]).view(a.run, data_dir=a.data_dir,
                                                           **({"bg_pose": a.bg_pose} if a.bg_pose else {}))
        if a.mesh:
            doc = metrics.mesh_eval(view, a.mesh, a.out, cam_stride=a.cam_stride)
            print(f"[evaluate] mesh {a.mesh}: ok={doc['ok']} {doc['size']} notes={doc['notes']}")
        else:
            evaluate.evaluate(view, a.out, frames=_ints(a.frames), cameras=_ints(a.cameras), videos=a.videos,
                              gauss_near_frac=a.gauss_near_frac)
    except NotApplicable as e:
        print(f"evaluate: not applicable: {e}", file=sys.stderr)
        sys.exit(EXIT_NA)


if __name__ == "__main__":
    main()
