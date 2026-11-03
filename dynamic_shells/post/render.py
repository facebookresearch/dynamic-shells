# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Trajectory videos of a run's gaussians, for both upstreams through the run's view: RUN/renders/
<trajectory>.mp4. Trajectories: `replay` (the train cameras over the frames), `fixed` (frame 0's camera over the
frames), `arc` (SoM's `get_arc_w2cs`: around the train cameras' look-at point, `degree` wide, about their up)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import roma
import torch
import torch.nn.functional as F
from loguru import logger as guru

from dynamic_shells.post.view import Cam

TRAJECTORIES = ("replay", "fixed", "arc")


def get_lookat(origins: torch.Tensor, viewdirs: torch.Tensor) -> torch.Tensor:
    """The point closest to every ray (SoM's `flow3d.trajectories.get_lookat`)."""
    viewdirs = F.normalize(viewdirs, dim=-1)
    eye = torch.eye(3, device=origins.device, dtype=origins.dtype)[None]
    proj = eye - viewdirs[..., None] * viewdirs[..., None, :]
    return torch.linalg.lstsq(proj.sum(0), (proj @ origins[..., None]).sum(0)).solution[..., 0]


def lookat_w2cs(positions: torch.Tensor, lookat: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """(N, 4, 4) OpenCV w2cs at `positions` facing `lookat` (SoM's `get_lookat_w2cs`)."""
    fwd = F.normalize(lookat - positions, dim=-1)
    right = F.normalize(torch.cross(fwd, up[None].expand_as(fwd), dim=-1), dim=-1)
    down = F.normalize(torch.cross(fwd, right, dim=-1), dim=-1)
    c2w = torch.eye(4, device=positions.device).repeat(len(positions), 1, 1)
    c2w[:, :3, :3], c2w[:, :3, 3] = torch.stack([right, down, fwd], -1), positions
    return torch.linalg.inv(c2w)


def trajectory(view, kind: str, num: int, degree: float = 15.0) -> list[Cam]:
    """`num` cameras (frame, w2c, K) along `kind`; the frames replay the clip."""
    train = [f[0] for f in view.cameras("train")]
    T = view.num_frames
    ts = [min(int(i * T / num), T - 1) for i in range(num)]
    if kind == "replay":
        return [Cam(t, "traj", train[t].w2c, train[t].K, train[t].wh) for t in ts]
    if kind == "fixed":
        return [Cam(t, "traj", train[0].w2c, train[0].K, train[0].wh) for t in ts]
    if kind != "arc":
        raise ValueError(f"trajectory {kind!r}: one of {TRAJECTORIES}")
    c2ws = torch.linalg.inv(torch.stack([c.w2c for c in train]))
    up = -F.normalize(c2ws[:, :3, 1].mean(0), dim=-1)  # OpenCV y points down
    lookat = get_lookat(c2ws[:, :3, 3], c2ws[:, :3, 2])
    ref = c2ws[len(train) // 2, :3, 3]
    if not bool(torch.isfinite(lookat).all()) or float((ref - lookat).norm()) < 1e-6:  # parallel rays: a static camera
        lookat = ref + c2ws[len(train) // 2, :3, 2]
    thetas = torch.sin(torch.linspace(0.0, 2 * torch.pi, num + 1, device=ref.device)[:-1]) * degree / 360 * torch.pi
    pos = lookat + torch.einsum("nij,j->ni", roma.rotvec_to_rotmat(thetas[:, None] * up[None]), ref - lookat)
    w2cs = lookat_w2cs(pos, lookat, up)
    K = train[len(train) // 2].K
    return [Cam(t, "traj", w2cs[i], K, train[0].wh) for i, t in enumerate(ts)]


@torch.no_grad()
def render_video(view, kind: str = "arc", num: int | None = None, fps: float = 15.0, renderer: str = "own",
                 degree: float = 15.0) -> Path:
    import imageio.v2 as imageio

    cams = trajectory(view, kind, num or max(view.num_frames, 60), degree)
    frames = []
    for cam in cams:
        img = view.render(cam, renderer, need_depth=False)["img"].clamp(0, 1)
        frames.append((img.cpu().numpy() * 255).round().astype(np.uint8))
    path = view.path / "renders" / f"{kind}.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.mp4")
    imageio.mimwrite(tmp, frames, fps=fps, quality=8, macro_block_size=8)
    tmp.replace(path)
    guru.info(f"wrote {path}")
    return path
