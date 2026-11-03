# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The run view: what every post-hoc command reads of a run, whichever upstream trained it.
Types and the json writer only; `som_wrapper/view.py` and `d3dgs_wrapper/view.py` provide it (`load(run)`).

Every camera is in the run's world frame: the checkpoint's own normalisation, never a data cache's."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, NamedTuple, Protocol

from torch import Tensor

#: Exit code of a command that does not apply to the run (no such mesh, no held-out views): nothing written.
EXIT_NA = 3


class NotApplicable(Exception):
    """The command does not apply to this run; the entry points exit `EXIT_NA` with the message."""


class Cam(NamedTuple):
    t: int  # frame
    cam: str  # camera id: "0" for a monocular train camera, the Panoptic id, the SoM val camera
    w2c: Tensor  # (4, 4) OpenCV, in the run's world frame
    K: Tensor  # (3, 3)
    wh: tuple[int, int]


class Shot(NamedTuple):
    img: Tensor  # (H, W, 3) in [0, 1]
    valid: Tensor  # (H, W) the protocol's mask: SoM valid x covisible (val: covisible), D3DGS ones
    fg: Tensor | None  # SoM masks, Panoptic train segs; None on held-out Panoptic cameras
    gt: dict[str, Tensor]  # optional "depth" (z), "normal" (camera frame), "seg" (MOVi-F)


class RunView(Protocol):
    path: Path
    upstream: str
    dataset: str
    scene: str
    step: int
    cfg: dict
    active: frozenset[str]
    num_frames: int
    #: {name, split, mask, lpips_net, renderers, headline, deterministic}: the dataset's gaussian protocol.
    protocol: dict
    #: What the milo code reads as a scene: compute_poses_all, num_(fg_)gaussians, get_{scales,opacities,colors}_all,
    #: get_normals_all, backend (rendering.ours' knobs), mesh_near.
    model: Any

    #: Where a mesh's background is posed at frame t (`core.poses.mesh_pose_at`; recorded in mesh_<name>.json):
    #: D3DGS "frame0" (default) or "per-frame"; None where the upstream has one static background (SoM).
    bg_pose: str | None

    def poses(self, t: int | None) -> tuple[Tensor, Tensor]: ...  # (G, 3) means, (G, 4) wxyz; None = canonical

    def cameras(self, split: str, frames=None) -> list[list[Cam]]: ...  # "train" | "eval"; [i] = frames[i]'s

    def shot(self, cam: Cam, mask: str | None = None) -> Shot: ...  # mask: the protocol's, or "valid*covisible"

    def render(self, cam: Cam, renderer: str = "own") -> dict[str, Tensor]: ...  # img (H,W,3), depth (H,W), alpha

    def mesh(self, name: str = "live"): ...  # MeshBinding, checked against the run's step and population

    def photometric(self) -> Callable[[Tensor, Tensor, Tensor], dict]: ...  # (pred, gt, mask) -> psnr, ssim, lpips

    def tracking(self) -> dict | None: ...  # iPhone keypoints; MOVi-F GT tracks; else None

    def mesh_tracking(self, binding, colors) -> dict | None: ...  # the same protocol with the mesh as the model

    def ground_truth(self) -> Any | None: ...  # the MOVi-F ground truth (`MovifGT`), else None


def finite_or_none(value):
    """`value` with every non-finite float (and numpy/torch scalar) as None, recursively: json has no NaN."""
    if isinstance(value, dict):
        return {str(k): finite_or_none(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_or_none(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, doc: dict) -> Path:
    """`doc` to `path` atomically (temp file, fsync, rename), NaN as null."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(finite_or_none(doc), f, allow_nan=False, indent=1, sort_keys=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return path


def run_label(view) -> str:
    """The run a json names: `$DS_RUN_HOME` when set to a run on this host (a job scoring a node-local copy names the
    home run), else the view's own path."""
    home = os.environ.get("DS_RUN_HOME")
    return home if home and (Path(home) / "cfg.yaml").is_file() else str(view.path)


def flat_cams(per_frame: list[list[Cam]]) -> list[Cam]:
    return [c for cams in per_frame for c in cams]
