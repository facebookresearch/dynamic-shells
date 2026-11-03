# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Causal tearing (a variant the paper compares against): the trained run's shells torn online, frame by frame.

At frame t, `eq:tearing` takes the max relative length over the reference configuration and the frames <= t only:
an edge tears when it first exceeds the tolerance, and when that changes the clusters, they are re-derived (the same
`surface_components` vote as training's) and re-tetrahedralized, so the connectivity changes at each separation, as
with GauSTAR's re-meshing. Between changes the faces are fixed and the vertices move with the pivots. At the last
frame the max covers every frame, so the last connectivity is training's own tearing on the run's final state.

Everything else is the run's: its final pivots, learned occupancy, global Delaunay (`--milo.split-fg-bg` included),
tolerance and iso, and the mesh is marched as the loop's live mesh. Correspondence: within a connectivity,
vertex identity; at a change, each new vertex takes the canonical coordinates (`canon`) of its closest point on the
previous mesh at that frame ("closest-point carry"), chained, so `canon` is one space over the sequence.

Output: `out/tNNNN.npz` per frame, in the run's frame: `verts` (V, 3) f32, `faces` (F, 3) i32, `canon` (V, 3) f32,
`topo_id` (connectivity index), `face_label` (F,) i32 (cluster); `out/meta.json` (`changes`: the frames whose
connectivity differs from the previous frame's, `tear_frames`: those where a surface edge first tore).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from loguru import logger as guru
from torch import Tensor

from dynamic_shells.core.poses import pose_at
from dynamic_shells.milo.clustering import clustered_triangulate, surface_components
from dynamic_shells.milo.occupancy import occupancy_all
from dynamic_shells.milo.pivots import build_pivots, pose_pivots
from dynamic_shells.milo.tets import marching_tetrahedra, triangulate, triangulate_split

__all__ = ["canonical_partition", "causal_tearing", "closest_point_carry"]


def canonical_partition(labels: np.ndarray) -> np.ndarray:
    """(P,) labels renumbered by first appearance, so two labelings of one partition compare equal."""
    _, first, inv = np.unique(labels, return_index=True, return_inverse=True)
    rank = np.empty(len(first), dtype=np.int64)
    rank[np.argsort(first)] = np.arange(len(first))
    return rank[inv.reshape(-1)]


def _closest_on_triangles(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray):
    """Closest points of (N, 3) `p` on the (N, 3) triangles abc (Ericson, Real-Time Collision Detection 5.1.5)
    -> (N, 3) barycentrics (u, v, w) with q = u a + v b + w c."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = p - b
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = p - c
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    n = len(p)
    out = np.zeros((n, 3))
    done = np.zeros(n, dtype=bool)

    def put(mask, bary):
        nonlocal done
        m = mask & ~done
        out[m] = bary[m]
        done |= m

    eps = 1e-30
    one = np.ones(n)
    zero = np.zeros(n)
    put((d1 <= 0) & (d2 <= 0), np.stack([one, zero, zero], 1))  # vertex a
    put((d3 >= 0) & (d4 <= d3), np.stack([zero, one, zero], 1))  # vertex b
    v = d1 / np.where(np.abs(d1 - d3) > eps, d1 - d3, eps)
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), np.stack([1 - v, v, zero], 1))  # edge ab
    put((d6 >= 0) & (d5 <= d6), np.stack([zero, zero, one], 1))  # vertex c
    w = d2 / np.where(np.abs(d2 - d6) > eps, d2 - d6, eps)
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), np.stack([1 - w, zero, w], 1))  # edge ac
    den = (d4 - d3) + (d5 - d6)
    w = (d4 - d3) / np.where(np.abs(den) > eps, den, eps)
    put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), np.stack([zero, 1 - w, w], 1))  # edge bc
    s = va + vb + vc
    s = np.where(np.abs(s) > eps, s, eps)
    put(np.ones(n, dtype=bool), np.stack([va / s, vb / s, vc / s], 1)[:, [0, 1, 2]] * 0 +
        np.stack([1 - vb / s - vc / s, vb / s, vc / s], 1))  # interior
    return out


def closest_point_carry(query: np.ndarray, verts: np.ndarray, faces: np.ndarray, values: np.ndarray,
                        k: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """For each (N, 3) `query` point, the closest point on the mesh (`verts`, `faces`) among the `k` faces with the
    nearest centroids, and `values` (V, C) interpolated there. -> ((N, C) values, (N,) distances)."""
    from scipy.spatial import cKDTree

    if not len(faces):
        raise ValueError("closest-point carry onto an empty mesh")
    tri = verts[faces]  # (F, 3, 3)
    k = min(k, len(faces))
    _, cand = cKDTree(tri.mean(1)).query(query, k=k)
    cand = cand.reshape(len(query), k)
    best_d = np.full(len(query), np.inf)
    best_v = np.zeros((len(query), values.shape[1]))
    for j in range(k):
        f = cand[:, j]
        t = tri[f]
        bary = _closest_on_triangles(query, t[:, 0], t[:, 1], t[:, 2])
        q = (bary[:, :, None] * t).sum(1)
        d = np.linalg.norm(q - query, axis=1)
        val = (bary[:, :, None] * values[faces[f]]).sum(1)
        better = d < best_d
        best_d[better], best_v[better] = d[better], val[better]
    return best_v, best_d


def _labels(surf, running: Tensor, scale: Tensor, num_pivots: int, tol: float):
    comps = surface_components(surf.edge.cpu().numpy(), surf.faces.cpu().numpy(), running.cpu().numpy(),
                               scale.cpu().numpy(), num_pivots, tolerance=tol)
    return comps


@torch.no_grad()
def causal_tearing(model, cfg_milo: dict, iso: float, frames, mesh_pose_fn, out: Path,
                   meta: dict | None = None) -> dict:
    """Write the causal-tearing mesh of every frame of `frames` (in order) to `out/` (module doc). `cfg_milo`: the
    run's `milo` settings (n_pivots, std_factor, cluster_tolerance, split_fg_bg); `iso`:
    the level the loop marched at; `mesh_pose_fn(t)`: the pose a mesh is drawn at (`core.poses.mesh_pose_at`)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tic = time.perf_counter()
    tol = float(cfg_milo.get("cluster_tolerance", 1.0) or 0.0)
    if tol <= 0:
        raise ValueError("causal tearing needs a run trained with --milo.cluster-tolerance > 0")
    n_piv = int(cfg_milo.get("n_pivots", 2))
    pivots = build_pivots(model, n_piv, float(cfg_milo.get("std_factor", 3.0)))
    points = pivots.points
    split = cfg_milo.get("split_fg_bg", "off") or "off"
    if split != "off":
        tets_global = triangulate_split(points, pivots.gauss < pivots.num_fg, split)
    else:
        tets_global = triangulate(points)
    sdf = iso - occupancy_all(model).reshape(-1).to(points.device)
    surf = marching_tetrahedra(tets_global, sdf, num_verts=pivots.num_pivots)
    a, b = surf.edge[:, 0], surf.edge[:, 1]
    budget = tol * (pivots.scale[a] + pivots.scale[b])
    running = (pivots.points[a] - pivots.points[b]).norm(dim=-1)  # the reference configuration's lengths
    torn = torch.zeros_like(running, dtype=torch.bool)
    state = None  # (partition, tets, marched surface, canon (V, 3) np, face_label np)
    topo, changes, tear_frames, per_frame, n_written = -1, [], [], [], 0
    for t in frames:
        t = int(t)
        posed = pose_pivots(pivots, *pose_at(model, t, points.device))
        running = torch.maximum(running, (posed[a] - posed[b]).norm(dim=-1))
        now = running > budget
        new_tears = int((now & ~torn).sum())
        if new_tears:
            tear_frames.append(t)
        torn = now
        rebuilt = False
        if state is None or new_tears:
            comps = _labels(surf, running, pivots.scale, pivots.num_pivots, tol)
            part = canonical_partition(comps.pivot_label)
            if state is None or not np.array_equal(part, state[0]):
                labels, drop = comps.labels_and_drop(points.device)
                tets, _ = clustered_triangulate(points, labels, drop=drop)
                cs = marching_tetrahedra(tets, sdf, num_verts=pivots.num_pivots)
                canon_now = cs.positions(pivots.points).cpu().numpy().astype(np.float64)
                label = labels[cs.edge[:, 0]][cs.faces[:, 0]].cpu().numpy().astype(np.int32)
                if state is not None:  # the closest-point carry from the previous mesh, at this frame
                    mp = pivots_posed_mesh(pivots, mesh_pose_fn(t))
                    prev_v = state[2].positions(mp).cpu().numpy().astype(np.float64)
                    new_v = cs.positions(mp).cpu().numpy().astype(np.float64)
                    canon_now, dist = closest_point_carry(new_v, prev_v, state[2].faces.cpu().numpy(), state[3])
                    changes.append({"t": t, "carry_dist_median": float(np.median(dist)),
                                    "carry_dist_p95": float(np.quantile(dist, 0.95)),
                                    "clusters": int(comps.num_components)})
                state, topo, rebuilt = (part, tets, cs, canon_now, label), topo + 1, True
        cs = state[2]
        path = out / f"t{t:04d}.npz"
        rec = {"t": t, "topo_id": topo, "new_tears": new_tears, "rebuilt": rebuilt, "verts": cs.num_verts,
               "faces": cs.num_faces, "torn_surface_edges": int(torn.sum())}
        per_frame.append(rec)
        if path.is_file() and not rebuilt:
            continue
        v = cs.positions(pivots_posed_mesh(pivots, mesh_pose_fn(t)))
        tmp = path.with_name(f".{path.name}")
        with open(tmp, "wb") as fh:
            np.savez(fh, verts=v.float().cpu().numpy(), faces=cs.faces.int().cpu().numpy(),
                     canon=state[3].astype(np.float32), topo_id=np.int32(topo), face_label=state[4])
        tmp.replace(path)
        n_written += 1
    info = {**(meta or {}), "method": "causal_tearing", "tolerance": tol, "iso": iso, "split_fg_bg": split,
            "frames": [int(t) for t in frames], "connectivities": topo + 1, "changes": changes,
            "n_changes": len(changes), "tear_frames": tear_frames, "per_frame": per_frame,
            "tets_global": int(tets_global.shape[0]), "seconds": round(time.perf_counter() - tic, 1)}
    (out / "meta.json").write_text(json.dumps(info, indent=1))
    guru.info(f"causal tearing: {topo + 1} connectivities over {len(info['frames'])} frames "
              f"(changes at {[c['t'] for c in changes]}), {info['seconds']:.0f}s")
    return info


def pivots_posed_mesh(pivots, pose) -> Tensor:
    means, quats = pose
    return pose_pivots(pivots, means, quats)
