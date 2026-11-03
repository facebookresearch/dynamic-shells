# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Cluster pivots by the components of the surface that persists over frames.

A mesh vertex sits on one Delaunay edge between two pivots; it survives only if
that edge stays within `tolerance` times the two pivots' summed scales in every
frame, and a face survives only if its three vertices do. Each pivot takes the
component most of its surviving vertices voted for, and every cluster is then
re-triangulated on its own (`clustered_triangulate`), so no face can span two.

Index spaces are the hazard: `edge` rows are surface vertices and its values
pivots; `faces` rows are faces and its values surface vertices; `keep_vert` is
indexed by surface vertex.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from dynamic_shells.core.poses import for_each_pose
from dynamic_shells.milo.pivots import pose_pivots
from dynamic_shells.milo.tets import triangulate, unique_tet_edges

__all__ = ["EdgeStretch", "SurfaceComponents", "clustered_triangulate", "components_of",
           "pivot_edge_max_length", "surface_components"]


@dataclass(frozen=True)
class SurfaceComponents:
    """A partition of the pivots, plus the surface evidence behind it."""

    #: (P,) label per pivot, dense from 0; pivots the surviving surface never
    #: touched all share `topology_less`.
    pivot_label: np.ndarray
    #: (V,) the same labels per surface vertex, or -1 when its faces all died or
    #: its component won the vote for no pivot.
    vert_label: np.ndarray
    keep_vert: np.ndarray  # (V,) hosting edge stayed within budget in every frame
    keep_face: np.ndarray  # (F,) all three hosting edges survived
    #: (P,) pivot is an endpoint of some sign-crossing edge, whatever the
    #: tolerance: the ceiling `labelled` is measured against.
    incident: np.ndarray
    num_components: int  # clusters that own surface, not counting `topology_less`
    topology_less: int | None
    tolerance: float

    @property
    def labelled(self) -> np.ndarray:
        if self.topology_less is None:
            return self.pivot_label >= 0
        return self.pivot_label != self.topology_less

    def labels_and_drop(self, device) -> tuple[Tensor, tuple[int, ...]]:
        """(P,) long labels on `device` and the `drop` that `clustered_triangulate` takes."""
        return (torch.as_tensor(self.pivot_label, dtype=torch.long, device=device),
                () if self.topology_less is None else (self.topology_less,))

    def summary(self, is_fg: np.ndarray) -> dict:
        """Rates overall and per `_fg`/`_bg`: `incident` (the ceiling), `lost` (of the
        incident pivots, how many the criterion cut loose), `largest`, and
        `welded*`, the components shared by foreground and background."""
        is_fg = np.asarray(is_fg, bool)
        labels, real = self.pivot_label, self.labelled
        out = {"tolerance": self.tolerance}
        out["kept_verts"] = float(self.keep_vert.mean()) if self.keep_vert.size else 0.0
        out["kept_faces"] = float(self.keep_face.mean()) if self.keep_face.size else 0.0
        out["components"] = self.num_components
        parts = [("", np.ones(len(labels), bool))]
        if len(labels):
            parts += [("_fg", is_fg), ("_bg", ~is_fg)]
        for name, sel in parts:
            if not sel.any():
                continue
            mine = labels[sel & real]
            sizes = np.bincount(mine) if mine.size else np.zeros(1)
            out[f"incident{name}"] = float(self.incident[sel].mean())
            out[f"labelled{name}"] = float(real[sel].mean())
            can = sel & self.incident
            out[f"lost{name}"] = float((can & ~real).sum() / can.sum()) if can.any() else 0.0
            out[f"largest{name}"] = float(sizes.max() / max(mine.size, 1))
            if name:
                out[f"components{name}"] = len(np.unique(mine))

        if real.any():
            width = int(labels.max()) + 1
            has_fg = np.bincount(labels[is_fg & real], minlength=width) > 0
            has_bg = np.bincount(labels[~is_fg & real], minlength=width) > 0
            shared = has_fg & has_bg
            out["components_welded"] = int(shared.sum())
            for name, sel in (("_fg", is_fg), ("_bg", ~is_fg)):
                mine = labels[sel & real]
                out[f"welded{name}"] = float(shared[mine].mean()) if mine.size else 0.0
        return out


def surface_components(
    edge: np.ndarray,
    faces: np.ndarray,
    max_len: np.ndarray,
    scale: np.ndarray,
    num_pivots: int,
    tolerance: float = 1.0,
) -> SurfaceComponents:
    """Cluster pivots by the connected components of the persistent surface.

    :param edge: (V, 2) `MarchedSurface.edge`, `edge[:, 0] < edge[:, 1]`.
    :param faces: (F, 3) `MarchedSurface.faces`.
    :param max_len: (V,) the longest each hosting edge ever is (`EdgeStretch.of`).
    :param scale: (P,) `PivotSet.scale`, each pivot's half of the budget.
    :param tolerance: an edge may reach `tolerance * (s_i + s_j)`. The component
        count is not monotone in it.

    No face, or no surviving face, puts every pivot in one `topology_less` cluster.
    """
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("edge_scale_tolerance must be finite and positive")

    edge = np.ascontiguousarray(edge, dtype=np.int64).reshape(-1, 2)
    faces = np.ascontiguousarray(faces, dtype=np.int64).reshape(-1, 3)
    num_verts = len(edge)

    incident = np.zeros(num_pivots, dtype=bool)
    incident[edge.reshape(-1)] = True

    # `<=` is inclusive on purpose: the budget is a reachable length.
    budget = tolerance * (scale[edge[:, 0]] + scale[edge[:, 1]])
    keep_vert = np.asarray(max_len, dtype=np.float64).reshape(-1) <= budget
    keep_face = keep_vert[faces].all(axis=1) if len(faces) else np.zeros(0, dtype=bool)
    kept = faces[keep_face]
    evidence = {"keep_vert": keep_vert, "keep_face": keep_face, "incident": incident,
                "tolerance": float(tolerance)}

    if not len(kept):
        return SurfaceComponents(
            pivot_label=np.zeros(num_pivots, dtype=np.int64),
            vert_label=np.full(num_verts, -1, dtype=np.int64),
            num_components=0, topology_less=0, **evidence)

    # Components span ALL V vertices: dropped ones are singletons that consume
    # ids, and the vote's tie-break reads those ids. Shrinking the node set gives
    # the same partition but a different winner on every tie.
    vertex_comp, num_comp = _connected_components(kept, num_verts)
    active = np.unique(kept)
    pivot_label, comp_label, topology_less, num_components = _majority(
        active, edge, vertex_comp, num_comp, num_pivots)

    vert_label = np.full(num_verts, -1, dtype=np.int64)
    vert_label[active] = comp_label[vertex_comp[active]]
    return SurfaceComponents(pivot_label=pivot_label, vert_label=vert_label,
                             num_components=num_components, topology_less=topology_less,
                             **evidence)


def _connected_components(faces: np.ndarray, num_verts: int) -> tuple[np.ndarray, int]:
    """(V,) component id per surface vertex, over all three sides of every face."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    rows = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 0]])
    cols = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 2]])
    graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)),
                       shape=(num_verts, num_verts))
    count, labels = connected_components(graph, directed=False)
    return _relabel_by_first_member(labels, count), count


def _relabel_by_first_member(labels: np.ndarray, count: int) -> np.ndarray:
    """Ids ascending by smallest member (a union-find's numbering), which the
    majority vote's tie-break depends on; scipy's differs."""
    _, first = np.unique(labels, return_index=True)
    rank = np.empty(count, dtype=np.int64)
    rank[np.argsort(first)] = np.arange(count, dtype=np.int64)
    return rank[labels]


def _majority(
    active: np.ndarray,
    edge: np.ndarray,
    vertex_comp: np.ndarray,
    num_comp: int,
    num_pivots: int,
) -> tuple[np.ndarray, np.ndarray, int | None, int]:
    """`(pivot_label, comp_label, topology_less, num_components)`: each pivot takes
    the component most of its surviving vertices voted for; `comp_label` maps a
    component id to its label, or -1 if it won nothing."""
    # Packing gives `np.unique(axis=0)`'s order since the second field < num_comp.
    key = edge[active].reshape(-1) * np.int64(num_comp) + np.repeat(vertex_comp[active], 2)
    key, counts = np.unique(key, return_counts=True)
    pair_pivot, pair_comp = np.divmod(key, np.int64(num_comp))

    # lexsort's primary key is the LAST: pivot asc, count desc, component asc.
    # `counts` is signed, so the negation cannot wrap.
    order = np.lexsort((pair_comp, -counts, pair_pivot))
    ordered = pair_pivot[order]
    wins = np.concatenate(([True], ordered[1:] != ordered[:-1]))

    assignment = np.full(num_pivots, -1, dtype=np.int64)
    assignment[ordered[wins]] = pair_comp[order][wins]
    assigned = assignment >= 0

    present = np.unique(assignment[assigned])
    comp_label = np.full(num_comp, -1, dtype=np.int64)
    comp_label[present] = np.arange(len(present), dtype=np.int64)

    pivot_label = np.empty(num_pivots, dtype=np.int64)
    pivot_label[assigned] = comp_label[assignment[assigned]]
    if assigned.all():
        return pivot_label, comp_label, None, len(present)
    topology_less = len(present)
    pivot_label[~assigned] = topology_less
    return pivot_label, comp_label, topology_less, len(present)


@dataclass
class EdgeStretch:
    """The longest each Delaunay edge gets over the canonical pose and `frames`.

    The canonical pose is included because the Delaunay was built in it, which
    makes the criterion a superset of GOF's canonical large-edge test.
    """

    key: Tensor  # (U,) int64, ASCENDING: e0 * num_pivots + e1, e0 < e1
    max_len: Tensor  # (U,)
    num_pivots: int
    frames: list[int]
    seconds: float

    def of(self, edge: Tensor) -> Tensor:
        """(V,) max length of each (V, 2) pivot pair; a miss means another run's tets."""
        query = (edge[:, 0] * self.num_pivots + edge[:, 1]).to(self.key.device)
        idx = torch.searchsorted(self.key, query).clamp_(max=self.key.numel() - 1)
        hit = self.key[idx] == query
        if not bool(hit.all()):
            raise ValueError(
                f"{int((~hit).sum())} of {hit.numel()} marched edges are not in "
                "this stretch table: it was measured over a different "
                "tetrahedralization. Rebuild it with MeshRun.ensure_stretch()."
            )
        return self.max_len[idx].to(edge.device)


@torch.no_grad()
def pivot_edge_max_length(
    model,
    pivots,
    tets: Tensor,
    frames: list[int],
    pose_chunk: int = 16,
) -> EdgeStretch:
    """Pose every pivot at every frame and keep the longest each edge of `tets` reaches."""
    device = pivots.points.device
    num_pivots = pivots.num_pivots
    start = time.perf_counter()

    a, b = unique_tet_edges(tets, num_pivots).unbind(1)
    key = a * num_pivots + b

    running = (pivots.points[a] - pivots.points[b]).norm(dim=-1)

    def visit(j, means, quats):
        posed = pose_pivots(pivots, means, quats)
        torch.maximum(running, (posed[a] - posed[b]).norm(dim=-1), out=running)

    for_each_pose(model, frames, visit, pose_chunk, device)
    return EdgeStretch(key=key, max_len=running, num_pivots=num_pivots, frames=list(frames),
                       seconds=time.perf_counter() - start)


def components_of(surf, stretch: EdgeStretch, pivots, tolerance: float
                  ) -> tuple[SurfaceComponents, Tensor, tuple[int, ...]]:
    """The persistent components of the march `surf` over `pivots`, with the (P,) long labels
    and the `drop` that `clustered_triangulate` takes for them."""
    comps = surface_components(surf.edge.cpu().numpy(), surf.faces.cpu().numpy(),
                               stretch.of(surf.edge).cpu().numpy(), pivots.scale.cpu().numpy(),
                               pivots.num_pivots, tolerance=tolerance)
    return comps, *comps.labels_and_drop(pivots.points.device)


@torch.no_grad()
def clustered_triangulate(
    points: Tensor,
    labels: Tensor,
    drop: tuple[int, ...] = (),
    method: str = "scipy",
) -> tuple[Tensor, dict[int, str]]:
    """One Delaunay per label, concatenated, indexed back into `points`.

    A tet built inside one cluster cannot reference another's pivot, so no
    marched face spans two labels. Labels in `drop` (the topology-less bucket)
    and labels Qhull cannot triangulate are returned with the reason.
    """
    from dynamic_shells.milo.tets import _tetranerf, orient, qhull_many

    out: list[Tensor] = []
    skipped: dict[int, str] = {}
    order = torch.argsort(labels, stable=True)
    uniq, counts = torch.unique_consecutive(labels[order], return_counts=True)
    jobs = []
    for label, idx in zip(uniq.tolist(), order.split(counts.tolist())):
        if label in drop:
            skipped[label] = "topology-less"
            continue
        if idx.numel() < 4:
            skipped[label] = f"only {idx.numel()} pivots"
            continue
        jobs.append((label, idx))
    if _tetranerf(method) is not None:
        from scipy.spatial import QhullError

        for label, idx in jobs:
            try:
                out.append(idx[triangulate(points[idx], method, joggle=False)])
            except QhullError as e:
                skipped[label] = f"{type(e).__name__}: {str(e).splitlines()[0][:80]}"
    else:
        # Every cluster's Qhull at once, on one host copy; then one winding pass over all the tets, which is each
        # cluster's own: a tet's signed volume reads only its corners.
        host, order_host = points.detach().cpu().numpy(), order.cpu()
        offsets = [0, *torch.cumsum(counts, 0).tolist()]
        start = {lab: (a, b) for lab, a, b in zip(uniq.tolist(), offsets[:-1], offsets[1:])}
        idx_host = [order_host[slice(*start[label])].numpy() for label, _ in jobs]
        for (label, idx), ih, s in zip(jobs, idx_host, qhull_many([host[i] for i in idx_host], joggle=False)):
            if isinstance(s, Exception):
                skipped[label] = f"{type(s).__name__}: {str(s).splitlines()[0][:80]}"
            else:
                out.append(idx[torch.from_numpy(np.ascontiguousarray(s)).to(idx.device).long()])
        if out:
            out = [orient(points, torch.cat(out, dim=0))]
    if not out:
        raise ValueError("no cluster could be triangulated: "
                         + "; ".join(f"{k}: {v}" for k, v in list(skipped.items())[:5]))
    return torch.cat(out, dim=0), skipped
