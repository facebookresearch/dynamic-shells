# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Kubric (MOVi-F) geometry: the mesh against the ground-truth depth and normal maps at every frame.

Per frame, the mesh (DATASET WORLD = the Kubric world) is rendered at the ground truth's own raster (`MovifGT.cam(t)`,
which handles its +0.25 px offset) and scored by `post/gt.py`'s `map_errors` over the foreground pixels (instance seg
!= 0) with a valid depth: depth AbsRel and delta < 1.05 relative to the ground-truth z, unsigned normal angles,
coverage (the share of those pixels the mesh covers). The scene value of each is its mean over the frames.
"""

from __future__ import annotations

import math

import torch

from dynamic_shells.post.metrics import _gt_frame


@torch.no_grad()
def evaluate(S, mesh, G) -> dict:
    """{gt: the frame means, gt_per_frame: each key's value per frame} of `mesh` against the ground truth `G`
    (`protocol.movif_gt`)."""
    per = []
    for t in range(S.T):
        per.append({} if mesh.num_faces == 0 else _gt_frame(G, mesh.verts(t), mesh.faces, t))
    keys = sorted({k for f in per for k, v in f.items() if isinstance(v, (int, float))})
    return {"gt": {k: _mean([f.get(k) for f in per]) for k in keys},
            "gt_per_frame": {k: [f.get(k) for f in per] for k in keys}}


def _mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float)) and math.isfinite(x)]
    return sum(xs) / len(xs) if xs else None
