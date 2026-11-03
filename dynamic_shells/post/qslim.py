# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Sequence QSlim by Zhongshi Jiang.
"""Temporally coherent, edge-collapse QEM/QSlim (stdlib + NumPy only).

Public API: qslim_sequence(faces, frame_verts, target_faces, reduce="mean").
Positions are optimized INDEPENDENTLY in each frame; only collapse decisions
and topology are shared. No temporal regularizer or post-filter is used.

Policy
------
* Strict topology validation: oriented triangular 2-manifolds, possibly with
  boundary and disconnected components. Nonmanifold edges/vertex fans,
  duplicate faces, repeated indices and nonfinite values raise
  MeshValidationError. Input triangles with degenerate shape or area <= 1e-10
  square metres in ANY frame cause their vertex neighborhoods to be frozen,
  explicitly reported by MeshGuardWarning. Baseline defects are preserved,
  never silently deleted/repaired; no new degenerate triangles are permitted.
* Full local link/duplicate-face checks; components cannot disappear. Boundary
  loops cannot be joined through interior edges. Boundary-edge placements stay
  on that edge's segment in each frame; interior-to-boundary collapses keep the
  boundary endpoint stationary. Initial boundary-plane quadrics penalize
  silhouette changes, but are NOT a guarantee of exact silhouette preservation.
* Surviving incident triangles must have positive before/after normal dot product
  and nondegenerate shape in EVERY frame. If the unconstrained QEM optimum is
  inadmissible, endpoint/midpoint alternatives are considered per frame. An
  edge with no admissible placement in any frame is rejected.
* The budget is a ceiling: the final legal collapse may undershoot by one face
  when closed-manifold parity prevents equality. An unreachable ceiling emits
  TargetNotReachedWarning and returns the actual mesh. LAST_STATS distinguishes
  exact equality, a safe undershoot, and an unreachable budget.
* source is the retained original vertex ID, NOT a barycentric map or a claim
  that an optimized vertex is still at its original position. IDs are unique.

Numerics/performance
--------------------
Coordinates are normalized separately per component and frame, with physical
area-weighted QEM costs recovered by scale**4 (one common scalar is omitted).
This avoids origin/scale-dependent singular solves. Packed float64 quadrics use
10 values per vertex/frame: ~720 MB for T=150,V=60,000, plus ~216 MB working
positions and a ~108 MB float32 world-coordinate cache, Python adjacency/heap,
input, output, and bounded scratch. Budget
roughly 2-3 GiB total, depending on input dtype and heap history. Initial planes
and edge costs are chunked; costs are NOT globally recomputed after a collapse.
The heap uses lazy per-edge tickets and periodic stale-entry compaction.
Only changed-QEM/boundary edges and locally invalidated rejected/repriced edges
are recosted. Geometry is checked lazily when an edge reaches the heap front.
Python topology bookkeeping and all-frame geometry can still take minutes on
large/deep reductions.
"""

import heapq
import numbers
import warnings

import numpy as np

__all__ = ["qslim_sequence", "MeshValidationError", "MeshGuardWarning",
           "TargetNotReachedWarning", "LAST_STATS"]

# Diagnostics for the last public call. Updated in place, not thread-safe;
# copy immediately if retaining results across subsequent calls.
LAST_STATS = {}


class MeshValidationError(ValueError):
    """Input is not a finite, nondegenerate oriented triangular 2-manifold."""


class MeshGuardWarning(RuntimeWarning):
    """Baseline near-degenerate triangle neighborhoods are locked, not repaired."""


class TargetNotReachedWarning(RuntimeWarning):
    """Topology/geometry constraints or collapse granularity stopped reduction."""


# Dimensionless shape/normal tolerances, not world-unit area thresholds.
_AREA_REL_EPS = 1e-12
_NORMAL_DOT_EPS = 1e-12
_SOLVE_DET_EPS = 1e-10
_BOUNDARY_WEIGHT = 10.0
_EDGE_CHUNK = 1024
_FACE_CHUNK = 8192
_BASELINE_AREA_EPS = 1e-10  # square metres


def _near_degenerate(twice_area, scale):
    # sqrt form avoids scale**2 overflow/underflow for disparate component units.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return np.sqrt(twice_area) * scale <= np.sqrt(2 * _BASELINE_AREA_EPS)


def _normals(triangles):
    """Stable dimensionless normals and validity, for arbitrary leading axes."""
    e1 = triangles[..., 1, :] - triangles[..., 0, :]
    e2 = triangles[..., 2, :] - triangles[..., 0, :]
    scale = np.maximum(np.max(np.abs(e1), axis=-1),
                       np.max(np.abs(e2), axis=-1))
    valid = np.isfinite(scale) & (scale > 0)
    denom = np.where(valid, scale, 1.0)
    normal = np.cross(e1 / denom[..., None], e2 / denom[..., None])
    length = np.sqrt(np.sum(normal * normal, axis=-1))
    valid &= np.isfinite(length) & (length > _AREA_REL_EPS)
    return normal, length, valid


def _geometry_valid(old_triangles, new_triangles):
    """Return [T] admissibility; inputs [T,N,3,3], empty N is admissible."""
    old_n, old_len, old_ok = _normals(old_triangles)
    new_n, new_len, new_ok = _normals(new_triangles)
    dot = np.sum(old_n * new_n, axis=-1)
    return np.all(old_ok & new_ok & np.all(np.isfinite(new_triangles), axis=(-1, -2))
                  & (dot > _NORMAL_DOT_EPS * old_len * new_len), axis=1)


def _packed_planes(plane, weight):
    x, y, z, w = np.moveaxis(plane, -1, 0)
    return np.stack((x*x, x*y, x*z, y*y, y*z, z*z,
                     x*w, y*w, z*w, w*w), axis=-1) * weight[..., None]


def _quadric_values(q, p):
    x, y, z = np.moveaxis(p, -1, 0)
    value = (q[..., 0]*x*x + 2*q[..., 1]*x*y + 2*q[..., 2]*x*z
             + q[..., 3]*y*y + 2*q[..., 4]*y*z + q[..., 5]*z*z
             + 2*q[..., 6]*x + 2*q[..., 7]*y + 2*q[..., 8]*z + q[..., 9])
    # PSD quadrics can evaluate slightly negative through cancellation.
    return np.maximum(value, 0.0)


def _matvec(q, p):
    x, y, z = np.moveaxis(p, -1, 0)
    return np.stack((q[..., 0]*x + q[..., 1]*y + q[..., 2]*z,
                     q[..., 1]*x + q[..., 3]*y + q[..., 4]*z,
                     q[..., 2]*x + q[..., 4]*y + q[..., 5]*z), axis=-1)


def _candidate_positions(q, p0, p1, modes):
    """Return [4,E,T,3] candidates + [4,E,T] costs. modes: free/line/fix0/fix1.

    Scaled analytic cofactors avoid millions of tiny LAPACK calls. Ill-
    conditioned systems fall back to endpoints/midpoint, not arbitrary pinv
    null-space choices. A fixed boundary endpoint has only one candidate.
    """
    midpoint = (p0 + p1) * 0.5
    diagonal_scale = np.maximum.reduce((np.abs(q[..., 0]), np.abs(q[..., 3]),
                                        np.abs(q[..., 5])))
    s = np.where(diagonal_scale > 0, diagonal_scale, 1.0)
    a, b, c = q[..., 0]/s, q[..., 1]/s, q[..., 2]/s
    d, e, f = q[..., 3]/s, q[..., 4]/s, q[..., 5]/s
    c00, c01, c02 = d*f-e*e, c*e-b*f, b*e-c*d
    c11, c12, c22 = a*f-c*c, b*c-a*e, a*d-b*b
    det = a*c00 + b*c01 + c*c02
    stable = (det > _SOLVE_DET_EPS) & (a > 0) & (c22 > 0)
    invdet = 1.0 / np.where(stable, det, 1.0)
    rhs = -q[..., 6:9] / s[..., None]
    r0, r1, r2 = np.moveaxis(rhs, -1, 0)
    optimal = np.stack((c00*r0+c01*r1+c02*r2,
                        c01*r0+c11*r1+c12*r2,
                        c02*r0+c12*r1+c22*r2), axis=-1) * invdet[..., None]
    optimal = np.where((stable & np.all(np.isfinite(optimal), axis=-1))[..., None],
                       optimal, midpoint)

    line_rows = modes == 1
    if np.any(line_rows):
        direction = p1[line_rows] - p0[line_rows]
        q_line = q[line_rows]
        ad = _matvec(q_line, direction)
        denominator = np.sum(direction * ad, axis=-1)
        numerator = -np.sum(direction * (_matvec(q_line, p0[line_rows])
                                         + q_line[..., 6:9]), axis=-1)
        rel = diagonal_scale[line_rows] * np.sum(direction*direction, axis=-1)
        nonsingular = denominator > _SOLVE_DET_EPS * rel
        fraction = np.where(nonsingular,
                            numerator / np.where(nonsingular, denominator, 1.0), 0.5)
        optimal[line_rows] = (p0[line_rows]
                              + np.clip(fraction, 0.0, 1.0)[..., None] * direction)
    candidates = np.stack((optimal, p0, p1, midpoint), axis=0)
    for mode, point in ((2, p0), (3, p1)):
        rows = modes == mode
        candidates[:, rows] = point[rows][None, ...]
    costs = _quadric_values(q[None, ...], candidates)
    costs[~np.all(np.isfinite(candidates), axis=-1)] = np.inf
    return candidates, costs


def _validate_arrays(faces, frame_verts, target_faces, reduce):
    faces = np.asarray(faces)
    verts = np.asarray(frame_verts)
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise MeshValidationError("faces must have shape [F,3]")
    if not np.issubdtype(faces.dtype, np.integer) or faces.dtype == np.bool_:
        raise MeshValidationError("faces must have an integer dtype")
    if verts.ndim != 3 or verts.shape[2] != 3 or verts.shape[0] < 1:
        raise MeshValidationError("frame_verts must have shape [T,V,3] with T >= 1")
    if (not np.issubdtype(verts.dtype, np.number) or np.iscomplexobj(verts)
            or verts.dtype == np.bool_):
        raise MeshValidationError("frame_verts must contain real numeric coordinates")
    if not np.all(np.isfinite(verts)):
        raise MeshValidationError("frame_verts contains nonfinite coordinates")
    if (isinstance(target_faces, (bool, np.bool_))
            or not isinstance(target_faces, numbers.Integral)):
        raise ValueError("target_faces must be an integer, not bool")
    if not 0 <= target_faces <= len(faces):
        raise ValueError("target_faces must be between 0 and the input face count")
    if reduce not in ("mean", "max"):
        raise ValueError("reduce must be 'mean' or 'max'")
    if len(faces) and (np.min(faces) < 0 or np.max(faces) >= verts.shape[1]):
        raise MeshValidationError("face index out of range")
    faces = faces.astype(np.int64, copy=True)
    if len(faces):
        sorted_faces = np.sort(faces, axis=1)
        if np.any(np.diff(sorted_faces, axis=1) == 0):
            raise MeshValidationError("face has repeated vertex indices")
        if len(np.unique(sorted_faces, axis=0)) != len(faces):
            raise MeshValidationError("duplicate triangle (including reversed duplicates)")
    return faces, verts, int(target_faces)


class _Simplifier:
    def __init__(self, faces, verts, reduce):
        self.faces = faces
        self.original_vertex_count = verts.shape[1]
        self.frame_count = verts.shape[0]
        self.reduce = reduce
        used = np.unique(faces)
        self.source = used
        # Never allocate quadrics for unused input vertices.
        remap = np.full(verts.shape[1], -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        self.faces = remap[faces]
        self.vertex_count = len(used)
        self.vertex_faces = [set() for _ in used]
        self.neighbors = [set() for _ in used]
        for fi, (a, b, c) in enumerate(self.faces.tolist()):
            self.vertex_faces[a].add(fi)
            self.vertex_faces[b].add(fi)
            self.vertex_faces[c].add(fi)
            self.neighbors[a].update((b, c))
            self.neighbors[b].update((a, c))
            self.neighbors[c].update((a, b))
        oriented = np.concatenate((self.faces[:, (0, 1)], self.faces[:, (1, 2)],
                                   self.faces[:, (2, 0)]), axis=0)
        edge_keys = np.sort(oriented, axis=1)
        edges, inverse, counts = np.unique(edge_keys, axis=0, return_inverse=True,
                                           return_counts=True)
        if np.any(counts > 2):
            raise MeshValidationError("nonmanifold edge has more than two faces")
        directions = np.where(oriented[:, 0] < oriented[:, 1], 1, -1)
        balance = np.bincount(inverse, weights=directions, minlength=len(edges))
        if np.any((counts == 2) & (balance != 0)):
            raise MeshValidationError("inconsistent orientation across an interior edge")
        self.boundary = [set() for _ in used]
        boundary_edges = edges[counts == 1]
        for a, b in boundary_edges.tolist():
            self.boundary[a].add(b)
            self.boundary[b].add(a)
        self._validate_vertex_links()
        self.component = np.full(self.vertex_count, -1, dtype=np.int64)
        components = []
        for start in range(self.vertex_count):
            if self.component[start] >= 0:
                continue
            ci = len(components)
            stack, group = [start], []
            self.component[start] = ci
            while stack:
                v = stack.pop()
                group.append(v)
                for n in sorted(self.neighbors[v]):
                    if self.component[n] < 0:
                        self.component[n] = ci
                        stack.append(n)
            components.append(np.asarray(sorted(group), dtype=np.int64))
        self.positions = np.empty((self.vertex_count, self.frame_count, 3), dtype=np.float64)
        # Cache the actual returned dtype. Geometry checks use these coordinates,
        # not just mathematically equivalent normalization-space positions.
        self.world_positions = np.empty((self.vertex_count, self.frame_count, 3), dtype=np.float32)
        self.origins = np.empty((len(components), self.frame_count, 3), dtype=np.float64)
        self.scales = np.empty((len(components), self.frame_count), dtype=np.float64)
        for ci, group in enumerate(components):
            original_ids = used[group]
            # Frame-at-a-time gathers avoid another full T*V*3 temporary.
            for t in range(self.frame_count):
                points = verts[t, original_ids].astype(np.float64, copy=False)
                center = np.min(points, axis=0)*0.5 + np.max(points, axis=0)*0.5
                delta = points - center
                scale = np.max(np.abs(delta))
                if not np.isfinite(scale) or scale <= 0:
                    raise MeshValidationError("component has zero or unrepresentable extent")
                self.positions[group, t] = delta / scale
                with np.errstate(over="ignore", invalid="ignore"):
                    self.world_positions[group, t] = points
                self.origins[ci, t] = center
                self.scales[ci, t] = scale
        largest_scale = np.max(self.scales)
        self.cost_weights = (self.scales / largest_scale)**4
        if not np.all(np.isfinite(self.positions)):
            raise MeshValidationError("coordinate normalization produced nonfinite values")
        if not np.all(np.isfinite(self.world_positions)):
            raise FloatingPointError("input coordinates cannot be represented as finite float32")
        self.baseline_bad = np.zeros((self.frame_count, len(self.faces)), dtype=bool)
        self.frozen = np.zeros(self.vertex_count, dtype=bool)
        self.quadrics = np.zeros((self.vertex_count, self.frame_count, 10), dtype=np.float64)
        self._initial_quadrics(boundary_edges)
        guarded_faces = np.flatnonzero(np.any(self.baseline_bad, axis=0))
        if len(guarded_faces):
            bad_vertices = np.unique(self.faces[guarded_faces])
            locked = set(int(v) for v in bad_vertices)
            for v in bad_vertices:
                locked.update(self.neighbors[int(v)])
            self.frozen[sorted(locked)] = True
            warnings.warn("Guarded %d input triangles near-degenerate in at least one frame "
                          "(%d triangle-frame instances); locked %d vertex neighborhoods. "
                          "Baseline defects are preserved; they are not silently repaired."
                          % (len(guarded_faces), int(self.baseline_bad.sum()), len(locked)),
                          MeshGuardWarning, stacklevel=3)
        self.face_alive = np.ones(len(self.faces), dtype=bool)
        self.vertex_alive = np.ones(self.vertex_count, dtype=bool)
        self.face_count = len(self.faces)
        self.heap = []
        self.tickets = {}
        # Rejected and geometry-repriced edges need local reactivation when
        # neighboring face geometry/topology changes, even if their Q is unchanged.
        self.special = set()
        self.next_ticket = 0
        self.collapses = 0
        self.geometry_rejections = 0
        self.topology_rejections = 0
        self.edges_costed = 0
        self.initial_edges = edges

    def _validate_vertex_links(self):
        for v, incident in enumerate(self.vertex_faces):
            link = {n: set() for n in self.neighbors[v]}
            for fi in incident:
                other = [int(x) for x in self.faces[fi] if x != v]
                a, b = other
                link[a].add(b)
                link[b].add(a)
            degree_one = sum(len(ns) == 1 for ns in link.values())
            if (any(len(ns) not in (1, 2) for ns in link.values())
                    or degree_one != (2 if self.boundary[v] else 0)):
                raise MeshValidationError("nonmanifold vertex link at original vertex %d"
                                          % self.source[v])
            start = min(link)
            seen, stack = {start}, [start]
            while stack:
                n = stack.pop()
                for other in link[n]:
                    if other not in seen:
                        seen.add(other)
                        stack.append(other)
            if len(seen) != len(link):
                raise MeshValidationError("disconnected/bow-tie vertex fan at original vertex %d"
                                          % self.source[v])

    def _initial_quadrics(self, boundary_edges):
        for t in range(self.frame_count):
            frame_q = np.zeros((self.vertex_count, 10), dtype=np.float64)
            for start in range(0, len(self.faces), _FACE_CHUNK):
                fs = self.faces[start:start + _FACE_CHUNK]
                points = self.positions[fs, t]
                stable_normal, stable_length, valid = _normals(points)
                normal = np.cross(points[:, 1]-points[:, 0], points[:, 2]-points[:, 0])
                twice_area = np.linalg.norm(normal, axis=1)
                baseline_bad = (~valid | _near_degenerate(
                    twice_area, self.scales[self.component[fs[:, 0]], t]))
                self.baseline_bad[t, start:start+len(fs)] = baseline_bad
                world_triangles = self.world_positions[fs, t].astype(np.float64)
                world_normal, world_length, world_valid = _normals(world_triangles)
                world_valid &= (np.sum(stable_normal*world_normal, axis=1)
                                > _NORMAL_DOT_EPS * stable_length * world_length)
                world_cross = np.cross(world_triangles[:, 1]-world_triangles[:, 0],
                                       world_triangles[:, 2]-world_triangles[:, 0])
                world_valid &= ~_near_degenerate(np.linalg.norm(world_cross, axis=1), 1.0)
                if np.any(~world_valid & ~baseline_bad):
                    raise FloatingPointError("float32 conversion flips or degenerates an input triangle")
                unit = stable_normal / np.where(valid, stable_length, 1.0)[:, None]
                unit[~valid] = 0.0
                plane = np.column_stack((unit, -np.sum(unit*points[:, 0], axis=1)))
                q = _packed_planes(plane, np.where(valid, twice_area * 0.5, 0.0))
                for corner in range(3):
                    np.add.at(frame_q, fs[:, corner], q)
            for start in range(0, len(boundary_edges), _FACE_CHUNK):
                es = boundary_edges[start:start + _FACE_CHUNK]
                fis = np.fromiter((next(iter(self.vertex_faces[int(a)]
                                             & self.vertex_faces[int(b)])) for a, b in es),
                                  dtype=np.int64, count=len(es))
                triangles = self.positions[self.faces[fis], t]
                normal, length, valid = _normals(triangles)
                normal /= np.where(valid, length, 1.0)[:, None]
                normal[~valid] = 0.0
                p0, p1 = self.positions[es[:, 0], t], self.positions[es[:, 1], t]
                direction = p1 - p0
                length_squared = np.sum(direction*direction, axis=1)
                bn = np.cross(direction, normal)
                bn_length = np.linalg.norm(bn, axis=1)
                usable = valid & (bn_length > 0)
                bn /= np.where(usable, bn_length, 1.0)[:, None]
                bn[~usable] = 0.0
                planes = np.column_stack((bn, -np.sum(bn*p0, axis=1)))
                q = _packed_planes(planes, np.where(usable, _BOUNDARY_WEIGHT * length_squared, 0.0))
                np.add.at(frame_q, es[:, 0], q)
                np.add.at(frame_q, es[:, 1], q)
            self.quadrics[:, t] = frame_q

    def _edge_mode(self, a, b):
        if (not self.vertex_alive[a] or not self.vertex_alive[b]
                or self.frozen[a] or self.frozen[b] or b not in self.neighbors[a]):
            return -1
        ba, bb = bool(self.boundary[a]), bool(self.boundary[b])
        if ba and bb:
            # Interior chords between boundary vertices would join/delete loops.
            return 1 if b in self.boundary[a] else -1
        if ba:
            return 2
        if bb:
            return 3
        return 0

    def _reduce_costs(self, costs, components):
        weighted = costs * self.cost_weights[components]
        if self.reduce == "mean":
            return np.mean(weighted, axis=-1)
        return np.max(weighted, axis=-1)

    def _push_edges(self, edges):
        if not len(edges):
            return
        for start in range(0, len(edges), _EDGE_CHUNK):
            block = np.asarray(edges[start:start + _EDGE_CHUNK], dtype=np.int64).reshape(-1, 2)
            modes = np.fromiter((self._edge_mode(int(a), int(b)) for a, b in block),
                                dtype=np.int8, count=len(block))
            for a, b in block[modes < 0].tolist():
                edge = (a, b)
                self.tickets.pop(edge, None)
                if self.vertex_alive[a] and self.vertex_alive[b] and b in self.neighbors[a]:
                    self.special.add(edge)
                else:
                    self.special.discard(edge)
            good = modes >= 0
            block, modes = block[good], modes[good]
            if not len(block):
                continue
            a, b = block[:, 0], block[:, 1]
            q = self.quadrics[a] + self.quadrics[b]
            _, candidate_costs = _candidate_positions(q, self.positions[a], self.positions[b], modes)
            costs = self._reduce_costs(np.min(candidate_costs, axis=0), self.component[a])
            self.edges_costed += len(block)
            for (a, b), cost in zip(block.tolist(), costs.tolist()):
                edge = (a, b)
                self.next_ticket += 1
                self.tickets[edge] = self.next_ticket
                heapq.heappush(self.heap, (cost, a, b, self.next_ticket))
        if len(self.heap) > max(4096, 3 * len(self.tickets)):
            self.heap = [item for item in self.heap
                         if self.tickets.get((item[1], item[2])) == item[3]]
            heapq.heapify(self.heap)

    def _topology(self, a, b):
        removed = self.vertex_faces[a] & self.vertex_faces[b]
        if len(removed) not in (1, 2) or self._edge_mode(a, b) < 0:
            return None
        opposite = set()
        for fi in removed:
            opposite.update(int(v) for v in self.faces[fi] if v != a and v != b)
        if (self.neighbors[a] & self.neighbors[b]) != opposite:
            return None
        surviving = sorted((self.vertex_faces[a] | self.vertex_faces[b]) - removed)
        if not surviving:
            # A connected component is never allowed to vanish.
            return None
        keep, drop = (b, a) if self._edge_mode(a, b) == 3 else (a, b)
        old = self.faces[surviving]
        new = np.where(old == drop, keep, old)
        keys = np.sort(new, axis=1)
        # The common-neighbor test alone fails on tetrahedron edges: links also
        # share a 1-simplex. Duplicate resulting faces detect that extra overlap.
        if np.any(np.diff(keys, axis=1) == 0) or len(np.unique(keys, axis=0)) != len(keys):
            return None
        return keep, drop, sorted(removed), surviving, new

    def _admissible_placement(self, a, b, topology):
        _, _, _, surviving, _ = topology
        old_faces = self.faces[surviving]
        triangles = self.world_positions[old_faces].transpose(2, 0, 1, 3).astype(np.float64)
        changed = (old_faces == a) | (old_faces == b)
        q = (self.quadrics[a] + self.quadrics[b])[None, ...]
        candidates, costs = _candidate_positions(q, self.positions[a][None, ...],
                                                 self.positions[b][None, ...],
                                                 np.array([self._edge_mode(a, b)]))
        ci = self.component[a]
        # Evaluate safety and cost at the actual float32 output positions. A
        # pre-cast float64 optimum is not a sufficient geometric safety check.
        with np.errstate(over="ignore", invalid="ignore"):
            world = (candidates[:, 0] * self.scales[ci][None, :, None]
                     + self.origins[ci][None, ...]).astype(np.float32)
            rounded = ((world.astype(np.float64) - self.origins[ci][None, ...])
                       / self.scales[ci][None, :, None])
            # Exactly the reconstruction _collapse will store in its float32
            # world-coordinate cache (normalization can lose very small bits).
            checked_world = (rounded * self.scales[ci][None, :, None]
                             + self.origins[ci][None, ...]).astype(np.float32)
        candidates[:, 0] = rounded
        costs = _quadric_values(q, rounded)
        costs[~np.all(np.isfinite(rounded), axis=-1)] = np.inf
        for k in range(len(candidates)):
            test = triangles.copy()
            test[:, changed, :] = np.broadcast_to(checked_world[k][:, None, :],
                                                   (self.frame_count, int(changed.sum()), 3))
            valid = _geometry_valid(triangles, test)
            cross = np.cross(test[:, :, 1]-test[:, :, 0], test[:, :, 2]-test[:, :, 0])
            new_area = np.linalg.norm(cross, axis=-1)
            valid &= ~np.any(_near_degenerate(new_area, 1.0), axis=1)
            costs[k, ~valid] = np.inf
        choice = np.argmin(costs, axis=0)
        per_frame_cost = costs[choice, np.arange(self.frame_count)]
        if not np.all(np.isfinite(per_frame_cost)):
            return None
        position = candidates[choice, 0, np.arange(self.frame_count)]
        cost = self._reduce_costs(per_frame_cost[None, ...], np.array([self.component[a]]))[0]
        return position, float(cost)

    def _collapse(self, a, b, topology, placement):
        keep, drop, removed, surviving, new_faces = topology
        touched = self.neighbors[a] | self.neighbors[b] | {a, b}
        old_boundary = {v: self.boundary[v].copy() for v in touched}
        incident = sorted(self.vertex_faces[a] | self.vertex_faces[b])
        for fi in incident:
            for v in self.faces[fi]:
                self.vertex_faces[int(v)].remove(fi)
        self.face_alive[removed] = False
        self.faces[surviving] = new_faces
        for fi in surviving:
            for v in self.faces[fi]:
                self.vertex_faces[int(v)].add(fi)
        self.positions[keep] = placement
        ci = self.component[keep]
        self.world_positions[keep] = (placement * self.scales[ci][:, None]
                                      + self.origins[ci]).astype(np.float32)
        self.quadrics[keep] += self.quadrics[drop]
        self.vertex_alive[drop] = False
        self.face_count -= len(removed)
        self.collapses += 1
        for v in sorted(touched):
            self.neighbors[v] = set()
            for fi in self.vertex_faces[v]:
                self.neighbors[v].update(int(n) for n in self.faces[fi] if n != v)
        for v in sorted(touched):
            self.boundary[v] = {n for n in self.neighbors[v]
                                if len(self.vertex_faces[v] & self.vertex_faces[n]) == 1}
        changed = {keep, drop} | {v for v in touched if self.boundary[v] != old_boundary[v]}
        recost = set()
        for v in sorted(touched):
            # Pre-collapse special/ticket edges touching drop will be stale but
            # must not remain live in dictionaries after the vertex is removed.
            for n in sorted(self.neighbors[v] | ({drop} if v != drop else set())):
                edge = (min(v, n), max(v, n))
                if not self.vertex_alive[edge[0]] or not self.vertex_alive[edge[1]]:
                    self.tickets.pop(edge, None)
                    self.special.discard(edge)
                elif v in changed or n in changed or edge in self.special:
                    recost.add(edge)
        self._push_edges(sorted(recost))

    def run(self, target):
        self._push_edges(self.initial_edges)
        while self.face_count > target and self.heap:
            lower_cost, a, b, ticket = heapq.heappop(self.heap)
            edge = (a, b)
            if self.tickets.get(edge) != ticket:
                continue
            self.tickets.pop(edge)
            topology = self._topology(a, b)
            if topology is None:
                self.special.add(edge)
                self.topology_rejections += 1
                continue
            result = self._admissible_placement(a, b, topology)
            if result is None:
                self.special.add(edge)
                self.geometry_rejections += 1
                continue
            placement, actual_cost = result
            if actual_cost > lower_cost:
                # A geometrically constrained alternative may be more costly
                # than the unconstrained lower bound. Reinsert to honor ordering.
                self.special.add(edge)
                self.next_ticket += 1
                self.tickets[edge] = self.next_ticket
                heapq.heappush(self.heap, (actual_cost, a, b, self.next_ticket))
                continue
            self.special.discard(edge)
            self._collapse(a, b, topology, placement)
        if self.face_count > target:
            warnings.warn("Requested at most %d faces; returned %d after %d collapses. "
                          "No admissible edge collapse remains "
                          "(component minimum/topology/boundary/all-frame geometry/guards)."
                          % (target, self.face_count, self.collapses),
                          TargetNotReachedWarning, stacklevel=3)
        return self.output()

    def statistics(self, target, result):
        return {
            "completed": True,
            "reduce": self.reduce,
            "input_faces": len(self.faces),
            "input_vertices": self.original_vertex_count,
            "used_input_vertices": self.vertex_count,
            "frames": self.frame_count,
            "components": len(self.scales),
            "target_faces": target,
            "output_faces": len(result[0]),
            "output_vertices": len(result[2]),
            "target_met": len(result[0]) <= target,
            "exact_target_reached": len(result[0]) == target,
            "collapses": self.collapses,
            "edges_costed": self.edges_costed,
            "topology_rejections": self.topology_rejections,
            "geometry_rejections": self.geometry_rejections,
            "baseline_guarded_faces": int(np.any(self.baseline_bad, axis=0).sum()),
            "baseline_triangle_frame_instances": int(self.baseline_bad.sum()),
            "frozen_vertices": int(self.frozen.sum()),
            "all_frame_float32_collapse_checks": True,
            "all_frame_output_degeneracy_check": True,
            "baseline_defects_preserved_not_repaired": True,
            "packed_quadric_bytes": int(self.quadrics.nbytes),
            "working_position_bytes": int(self.positions.nbytes),
            "float32_world_cache_bytes": int(self.world_positions.nbytes),
        }

    def output(self):
        final_faces = self.faces[self.face_alive]
        used = np.unique(final_faces)
        remap = np.full(self.vertex_count, -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        verts = self.world_positions[used].transpose(1, 0, 2).copy()
        if not np.all(np.isfinite(verts)):
            raise FloatingPointError("optimized float32 world-space positions are not finite")
        # Validate the actual returned dtype, exempting only recorded baseline
        # defects whose entire vertex neighborhoods were frozen.
        alive_ids = np.flatnonzero(self.face_alive)
        compact_faces = remap[final_faces]
        if len(used) > np.iinfo(np.int32).max:
            raise OverflowError("too many output vertices for the required int32 faces")
        for t in range(self.frame_count):
            for start in range(0, len(final_faces), _FACE_CHUNK):
                fs = compact_faces[start:start+_FACE_CHUNK]
                triangles = verts[t, fs].astype(np.float64)
                _, _, ok = _normals(triangles)
                cross = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
                ok &= ~_near_degenerate(np.linalg.norm(cross, axis=-1), 1.0)
                baseline = self.baseline_bad[t, alive_ids[start:start+len(fs)]]
                if not np.all(ok | baseline):
                    raise FloatingPointError("float32 output reconstruction creates a degenerate triangle")
        return compact_faces.astype(np.int32), verts, self.source[used].copy()


def qslim_sequence(faces, frame_verts, target_faces, reduce="mean"):
    """Simplify a fixed-connectivity sequence without modifying either input.

    Args:
        faces: integer [F,3] oriented triangular manifold connectivity.
        frame_verts: finite real [T,V,3], T>=1, in metres; near-degenerate
            input vertex neighborhoods are guarded (frozen) across all frames.
        target_faces: integer in [0,F]; maximum desired face count. The final
            legal collapse can undershoot by one face when exact parity fails.
        reduce: "mean" (mean of area-weighted per-frame quadric errors) or "max".
    Returns:
        int32 [F_new,3], float32 [T,V_new,3], int64 [V_new] original vertex IDs.
        One topology across T, compact vertices with no unused output rows.
    Raises:
        MeshValidationError / ValueError for unsafe mesh/argument inputs.
        FloatingPointError if world-coordinate reconstruction loses validity.
    Warns:
        MeshGuardWarning for preserved baseline near-degenerate neighborhoods.
        TargetNotReachedWarning if F_new > target_faces; inspect actual count.
    """
    LAST_STATS.clear()
    LAST_STATS["completed"] = False
    faces, verts, target = _validate_arrays(faces, frame_verts, target_faces, reduce)
    if not len(faces):
        result = (faces.astype(np.int32), np.empty((verts.shape[0], 0, 3), dtype=np.float32),
                  np.empty(0, dtype=np.int64))
        LAST_STATS.update(completed=True, input_faces=0, input_vertices=verts.shape[1],
                          frames=verts.shape[0], components=0, target_faces=target,
                          output_faces=0, output_vertices=0, target_met=True,
                          exact_target_reached=True, collapses=0, reduce=reduce,
                          baseline_guarded_faces=0, baseline_triangle_frame_instances=0,
                          frozen_vertices=0, all_frame_float32_collapse_checks=True,
                          all_frame_output_degeneracy_check=True)
        return result
    state = _Simplifier(faces, verts, reduce)
    result = state.output() if target == len(faces) else state.run(target)
    LAST_STATS.update(state.statistics(target, result))
    return result
