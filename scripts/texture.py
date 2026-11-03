# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Fit one flat colour per triangle of RUN/meshes/MESH.npz to the train views
(`dynamic_shells/post/texture.py`), whichever upstream trained it; `evaluate RUN --mesh MESH` scores it.

    python -m scripts.texture RUN MESH [--name N] [--iters 3000] [--no-video] [--frame-stride N]
        [--export-frames T ...] [--skip-refine] [--lr 0.01] [--lambda-dssim 0.2] [--seed 0] [--video-fps 15] [--uv S]

Writes RUN/textures/<name>/: faces_rgb.npy, fit.json, <name>.mp4 (GT | shaded | textured), <name>_tNNN.ply; for a
mesh that records its foreground faces (the post-processing, `qslim`) also the UV texture of them: uv.npz,
texture.png, <name>_uv_tNNN.obj (`--uv S`: its size, default 256 there; 0: none).
A refused or empty mesh writes fit.json with a `note`. Exit 3: no such mesh, nothing written.
"""

import argparse
import sys
from pathlib import Path

ITERS, LR, LAMBDA_DSSIM, SEED = 3000, 0.01, 0.2, 0  # dynamic_shells/milo/texture.py's DEFAULT_*


def parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--data-dir", type=Path, help="the scene's data (default cfg.yaml's, else the listed scene dir)")
    p.add_argument("mesh")
    p.add_argument("--name", default="")
    p.add_argument("--iters", type=int, default=ITERS)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--lambda-dssim", type=float, default=LAMBDA_DSSIM)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--skip-refine", action="store_true")
    p.add_argument("--no-video", dest="video", action="store_false")
    p.add_argument("--video-fps", type=float, default=15.0)
    p.add_argument("--export-frames", type=int, nargs="*", default=[0])
    p.add_argument("--frame-stride", type=int, help="fit on every k-th frame (default 1 SoM, 5 D3DGS)")
    p.add_argument("--uv", type=int, metavar="S", help="the UV texture's size (default 256 for qslim meshes; 0: none)")
    p.add_argument("--uv-min-steps", type=int, help="the UV fit's fewest optimizer steps (milo/uvtex.py MIN_STEPS)")
    p.add_argument("--uv-filter", choices=("linear", "linear-mipmap-linear"), help="the UV texture's lookup filter (linear)")
    p.add_argument("--uv-also", type=int, nargs="*", default=[], metavar="S",
                   help="more texture sizes fitted on the same atlas (texture_<S>.png), to compare")
    p.add_argument("--bg-pose", choices=("frame0", "per-frame"),
                   help="D3DGS: pose a mesh's background at frame 0, the refined frame it was built on (default), "
                        "or per frame")
    return p.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    from dynamic_shells.core.runmeta import read_meta
    from dynamic_shells.post import texture
    from dynamic_shells.post.view import EXIT_NA, NotApplicable
    from scripts._upstreams import wrapper

    try:
        if not (a.run / "meshes" / f"{a.mesh}.npz").is_file():
            raise NotApplicable(f"no meshes/{a.mesh}.npz")
        view = wrapper(read_meta(a.run)["upstream"]).view(a.run, data_dir=a.data_dir,
                                                           **({"bg_pose": a.bg_pose} if a.bg_pose else {}))
        texture.fit(view, a.mesh, name=a.name, iters=a.iters, lr=a.lr, lambda_dssim=a.lambda_dssim, seed=a.seed,
                    skip_refine=a.skip_refine, video=a.video, video_fps=a.video_fps,
                    export_frames=tuple(a.export_frames), frame_stride=a.frame_stride, uv=a.uv,
                    uv_fit={k: v for k, v in (("min_steps", a.uv_min_steps), ("filter_mode", a.uv_filter),
                                              ("also", tuple(a.uv_also) or None)) if v is not None})
    except NotApplicable as e:
        print(f"texture: not applicable: {e}", file=sys.stderr)
        sys.exit(EXIT_NA)


if __name__ == "__main__":
    main()
