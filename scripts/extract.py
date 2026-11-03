# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Extract a run's mesh into RUN/meshes/<NAME>.npz (`dynamic_shells/post/extract.py`), whichever
upstream trained it, plus a posed PLY per `--frames`.

    python -m scripts.extract RUN NAME [--no-taubin] [--no-qslim] [--taubin-iterations N] [--qslim-fraction F]
        [--qslim-target N] [--frames T ...]

NAME is `tqslim`, the post-processing (the live mesh's foreground Taubin-smoothed, then simplified by sequence QSlim
to 41% of its faces, one connectivity for the whole sequence), or `live`, the training loop's own mesh (SoM:
re-extracted with the recipe when not saved at this step). `--no-taubin` skips the smoothing and writes `qslim`,
`--no-qslim` skips the simplification and writes `taubin`; NAME `qslim` or `taubin` is the same.
Exit 3: not applicable, nothing written.
"""

import argparse
import sys
from pathlib import Path


def parse(argv=None) -> argparse.Namespace:
    from dynamic_shells.post.extract import POST, post_name

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--data-dir", type=Path, help="the scene's data (default cfg.yaml's, else the listed scene dir)")
    p.add_argument("name", choices=("live", *POST), help="basename under RUN/meshes/")
    p.add_argument("--no-taubin", action="store_true", help="the post-processing without Taubin smoothing (qslim)")
    p.add_argument("--no-qslim", action="store_true", help="the post-processing without QSlim (taubin)")
    p.add_argument("--taubin-iterations", type=int, metavar="N", help="Taubin's (lam, mu) step pairs (default 10)")
    p.add_argument("--qslim-fraction", type=float, metavar="F", help="share of the foreground faces kept (0.41)")
    p.add_argument("--qslim-target", type=int, metavar="N", help="a face count instead of the fraction")
    p.add_argument("--frames", type=int, nargs="*", default=[0], metavar="T", help="PLY frames")
    p.add_argument("--bg-pose", choices=("frame0", "per-frame"),
                   help="D3DGS: pose a mesh's background at frame 0, the frame it was built on (default), or per frame")
    a = p.parse_args(argv)
    if a.name == "live":
        if a.no_taubin or a.no_qslim:
            p.error("live is the training loop's own mesh: --no-taubin and --no-qslim go with the post-processing")
        return a
    taubin, qslim = POST[a.name]
    try:
        a.name = post_name(taubin and not a.no_taubin, qslim and not a.no_qslim)
    except ValueError as e:
        p.error(str(e))
    return a


def main(argv=None):
    a = parse(argv)
    from dynamic_shells.core.runmeta import read_meta
    from dynamic_shells.post.extract import extract
    from dynamic_shells.post.view import EXIT_NA, NotApplicable
    from scripts._upstreams import wrapper

    try:
        view = wrapper(read_meta(a.run)["upstream"]).view(a.run, data_dir=a.data_dir,
                                                           **({"bg_pose": a.bg_pose} if a.bg_pose else {}))
        extract(view, a.name, ply_frames=a.frames, taubin_iterations=a.taubin_iterations,
                qslim_fraction=a.qslim_fraction, qslim_target=a.qslim_target)
    except NotApplicable as e:
        print(f"extract: not applicable: {e}", file=sys.stderr)
        sys.exit(EXIT_NA)


if __name__ == "__main__":
    main()
