# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Render a run's gaussians along a trajectory into RUN/renders/<trajectory>.mp4
(`dynamic_shells/post/render.py`), whichever upstream trained it.

    python -m scripts.render RUN [--trajectory arc|replay|fixed] [--num N] [--fps 15] [--degree 15]
        [--renderer own|theirs]
"""

import argparse
from pathlib import Path


def parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--data-dir", type=Path, help="the scene's data (default cfg.yaml's, else the listed scene dir)")
    p.add_argument("--trajectory", choices=("arc", "replay", "fixed"), default="arc")
    p.add_argument("--num", type=int, help="video frames (default max(frames, 60))")
    p.add_argument("--fps", type=float, default=15.0)
    p.add_argument("--degree", type=float, default=15.0, help="arc: its width")
    p.add_argument("--renderer", default="own", help="D3DGS: own (as trained) or theirs")
    return p.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    from dynamic_shells.core.runmeta import read_meta
    from dynamic_shells.post.render import render_video
    from scripts._upstreams import wrapper

    view = wrapper(read_meta(a.run)["upstream"]).view(a.run, data_dir=a.data_dir)
    render_video(view, a.trajectory, a.num, a.fps, a.renderer, a.degree)


if __name__ == "__main__":
    main()
