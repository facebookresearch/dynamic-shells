# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The mesh's own shape over the sequence: roughness, connected components, size.

- roughness: per frame, the mean over manifold-edge face pairs (edges exactly two faces share) of 1 - |cos| between
  their normals, winding made consistent (`post/metrics.py` `smoothness`, `smooth_mean`); the scene value is its mean
  over the frames (empty frames skipped);
- components: per frame, the face-vertex connected components holding at least 0.1% of the frame's surface area;
  `component_changes` counts the frames where that number changes; `topology_changes` the frames whose faces differ
  from the previous frame's (0 with one connectivity).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from dynamic_shells.post.metrics import SHAPE, smoothness


@torch.no_grad()
def roughness(mesh) -> dict:
    per = {k: [] for k in (*SHAPE, "pairs")}
    for t in range(mesh.T):
        if mesh.num_faces == 0:
            for k in per:
                per[k].append(None)
            continue
        sm = smoothness(mesh.verts(t), mesh.faces)
        for k in per:
            v = sm.get(k)
            per[k].append(None if v is None or (isinstance(v, float) and math.isnan(v)) else v)

    def mean(xs):
        have = [x for x in xs if x is not None]
        return math.fsum(have) / len(have) if have else None

    return {"roughness": mean(per["smooth_mean"]), "shape": {k: mean(per[k]) for k in SHAPE}, "frames": mesh.T,
            "frames_scored": sum(x is not None for x in per["smooth_mean"]), "per_frame": per}


def components(faces: torch.Tensor, nv: int) -> np.ndarray:
    """(F,) connected-component id per face (faces sharing a vertex), ranked by face count (0 = the largest)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    f = faces.cpu().numpy()
    if len(f) == 0:
        return np.zeros(0, np.int64)
    rows = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    cols = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    g = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(nv, nv))
    _, lab = connected_components(g, directed=False)
    fl = lab[f[:, 0]]
    ids, inv, cnt = np.unique(fl, return_inverse=True, return_counts=True)
    rank = np.empty(len(ids), np.int64)
    rank[np.argsort(-cnt, kind="stable")] = np.arange(len(ids))
    return rank[inv]


def face_areas(verts, faces):
    a, b, c = verts[faces].unbind(1)
    return 0.5 * torch.linalg.cross(b - a, c - a, dim=-1).norm(dim=-1)


@torch.no_grad()
def connectivity(mesh) -> dict:
    ncomp = []
    comp = components(mesh.faces, mesh.num_verts) if mesh.num_faces else None
    for t in range(mesh.T):
        if comp is None:
            ncomp.append(0)
            continue
        area = face_areas(mesh.verts(t), mesh.faces).cpu().numpy()
        per = np.bincount(comp, weights=area)
        ncomp.append(int((per >= 1e-3 * per.sum()).sum()))
    return {"components_per_frame": ncomp, "components_mean": sum(ncomp) / len(ncomp) if ncomp else None,
            "component_changes": int(sum(ncomp[t] != ncomp[t - 1] for t in range(1, len(ncomp)))),
            "topology_changes": 0, "fixed_connectivity": True}


@torch.no_grad()
def evaluate(mesh) -> dict:
    """{shape: roughness and the other `SHAPE` means, per frame; connectivity; size; ok (every vertex finite, no
    empty frame)}."""
    finite = all(bool(torch.isfinite(mesh.verts(t)).all()) for t in range(mesh.T))
    return {"shape": roughness(mesh), "connectivity": connectivity(mesh),
            "size": {"verts": mesh.num_verts, "faces": mesh.num_faces},
            "ok": finite and mesh.num_faces > 0}
