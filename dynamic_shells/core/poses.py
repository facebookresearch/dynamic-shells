# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""`pose_at`/`for_each_pose`: every gaussian posed at given frames, through the scene's
`compute_poses_all`; `mesh_pose_at`: the same for posing a mesh, with a static background posed once."""

import torch


def pose_at(model, t: int | None, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """(G, 3) means and (G, 4) quats of every gaussian at frame `t`; None is canonical."""
    ts = None if t is None else torch.tensor([int(t)], device=device)
    means, quats = model.compute_poses_all(ts)
    return means[:, 0], quats[:, 0]


def mesh_pose_at(model, t: int | None, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """`pose_at` for posing a mesh at frame `t`. A scene whose background its upstream holds static but stores per
    frame says so with `bg_frame0` (D3DGS: their bg term pins every frame's background to the tracker's frame 0
    while the refine trains frame 0 freely, the frame its meshes are built on), and its background rows (`bg_rows`,
    (G,) bool) are posed at frame 0 at every frame: a static background meshes as one surface, with no step at
    frame 1. Any other scene, and `bg_frame0` False, gets exactly `pose_at`'s tensors."""
    means, quats = pose_at(model, t, device)
    if t is None or int(t) == 0 or not getattr(model, "bg_frame0", False):
        return means, quats
    m0, q0 = pose_at(model, 0, device)
    bg = model.bg_rows.to(means.device)[:, None]
    return torch.where(bg, m0, means), torch.where(bg, q0, quats)


def for_each_pose(model, ts, fn, chunk: int = 16, device=None) -> None:
    """`fn(j, means, quats)` with the (G, 3) and (G, 4) pose at frame `ts[j]`, for every `j`,
    `chunk` frames posed at a time. A callback, not a generator: the consumer's loop variable
    would keep the last chunk's views alive while the next chunk is posed.

    Each frame is posed once, in order of first appearance, and `fn` runs for each of its `j` in
    turn: several views of one frame (a multi-view rig) share its pose. With distinct frames (SoM's
    views) the calls and their order are those of one pose per view.
    """
    ts = [int(t) for t in ts]
    views: dict[int, list[int]] = {}
    for j, t in enumerate(ts):
        views.setdefault(t, []).append(j)
    frames, step = list(views), max(chunk, 1)
    for base in range(0, len(frames), step):
        chunk_ts = frames[base:base + step]
        means, quats = model.compute_poses_all(torch.tensor(chunk_ts, device=device, dtype=torch.long))
        for i, t in enumerate(chunk_ts):
            for j in views[t]:
                fn(j, means[:, i], quats[:, i])
        del means, quats  # before the next chunk's poses, or both are alive at once
