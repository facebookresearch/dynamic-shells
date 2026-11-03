# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Our Kubric MOVi-F benchmark (movif-bench v1) from the public data: `docs/data/kubric.md`.

    python -m scripts.data.kubric_benchmark fetch RAW                     # RAW/256x256/1.0.0: the TFDS validation split
    python -m scripts.data.kubric_benchmark convert RAW/256x256/1.0.0 V1  # V1/scenes/<s>/, V1/scenes.txt
    python -m scripts.data.kubric_benchmark gt V1 [--jobs N]              # V1/gt/<s>/{queries,gt}.npz
    python -m scripts.data.kubric_benchmark inputs V1                     # V1/inputs/{depth_da1,tracks2d_bootstapir}/<s>/
    python -m scripts.data.kubric_benchmark all RAW V1                    # the four in turn

Every step but fetch takes `--scenes A,B` (default: every scene, V1/scenes.txt; convert reads the whole split either
way, and writes scenes.txt). fetch, convert and gt run on a CPU; inputs wants a GPU, one process per scene on a
cluster (`--scenes S`). Then `python -m som_wrapper.movif layout V1 ROOT movif|movif_gtd` writes the training
layouts (`docs/data.md`).
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

from scripts.data import _kubric_gt, _kubric_inputs, _kubric_source


def scene_names(v1, scenes) -> list[str]:
    return scenes.split(",") if scenes else (Path(v1) / "scenes.txt").read_text().split()


def run_fetch(a):
    print(_kubric_source.fetch(a.raw, a.res, a.split), flush=True)


def run_convert(a):
    names = _kubric_source.convert(a.tfds_dir, a.v1, a.scenes.split(",") if a.scenes else None, a.split)
    print(f"{a.v1 / 'scenes.txt'}: {len(names)} scenes", flush=True)


def run_gt(a):
    jobs = [(a.v1, n) for n in scene_names(a.v1, a.scenes)]
    with Pool(a.jobs) as pool:
        for line in pool.imap(_kubric_gt.write_gt, jobs):
            print(line, flush=True)


def run_inputs(a):
    kw = {"depth": {"som": a.som, "model": a.da_model, "revision": a.da_revision},
          "tracks": {"som": a.som, "ckpt_dir": a.tapir_ckpt_dir}}
    for s in scene_names(a.v1, a.scenes):
        for product in a.products.split(","):
            _kubric_inputs.write_input(product, a.v1, s, a.out, **kw[product])


def run_all(a):
    a.tfds_dir = _kubric_source.fetch(a.raw, a.res, a.split)
    run_convert(a)
    run_gt(a)
    run_inputs(a)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    cmds = {}

    def cmd(name, fn, help_):
        cmds[name] = sub.add_parser(name, help=help_)
        cmds[name].set_defaults(fn=fn)
        return cmds[name]

    cmd("fetch", run_fetch, "download the TFDS split from gs://kubric-public (md5-checked) + MANIFEST.tsv")
    cmd("convert", run_convert, "TFDS folder -> V1/scenes/<s>/ and V1/scenes.txt").add_argument("tfds_dir", type=Path)
    cmd("gt", run_gt, "V1/gt/<s>/{queries,gt}.npz")
    cmd("inputs", run_inputs, "V1/inputs/{depth_da1,tracks2d_bootstapir}/<s>/ (GPU)")
    cmd("all", run_all, "fetch, convert, gt, inputs")
    for name in ("fetch", "all"):
        cmds[name].add_argument("raw", type=Path, help="download root (RAW/<res>/1.0.0)")
    for name in ("convert", "gt", "inputs", "all"):
        cmds[name].add_argument("v1", type=Path, help="benchmark root")
        cmds[name].add_argument("--scenes", default="", help="comma-separated scene names (default: all)")
    for name in ("fetch", "convert", "all"):
        cmds[name].add_argument("--split", default="validation")
    for name in ("fetch", "all"):
        cmds[name].add_argument("--res", default="256x256", help="TFDS config")
    for name in ("gt", "all"):
        cmds[name].add_argument("--jobs", type=int, default=1, help="scenes in parallel")
    for name in ("inputs", "all"):
        c = cmds[name]
        c.add_argument("--products", default="depth,tracks", help="depth (depth_da1), tracks (tracks2d_bootstapir)")
        c.add_argument("--out", type=Path, default=None, help="inputs root (default V1/inputs)")
        c.add_argument("--som", type=Path, default=_kubric_inputs.SOM, help="Shape of Motion tree (its preproc/)")
        c.add_argument("--da-model", default=_kubric_inputs.DA_MODEL, help="HF id or a local copy of it")
        c.add_argument("--da-revision", default=_kubric_inputs.DA_REVISION, help="HF revision (ignored for a dir)")
        c.add_argument("--tapir-ckpt-dir", type=Path, default=None,
                       help=f"directory of {_kubric_inputs.TAPIR_CKPT} (default SOM/preproc/checkpoints)")
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
