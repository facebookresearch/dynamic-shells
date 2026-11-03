# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Adapted from Gaussian Wrapping (pivot_based_mesh_extraction.py).
"""Offline extraction. `extract` does the expensive part once (pivots, Delaunay, occupancy);
`MeshRun.build` re-marches it as often as wanted, separated when `cluster_tolerance > 0`."""

from __future__ import annotations

import os
import time
import warnings
from dataclasses import dataclass, field, replace

import torch
from torch import Tensor

from dynamic_shells.milo.binding import MeshBinding, build_binding
from dynamic_shells.milo.clustering import (EdgeStretch, SurfaceComponents, clustered_triangulate,
                                            components_of, pivot_edge_max_length)
from dynamic_shells.milo.occupancy import (Carve, carve_occupancy, has_learned_occupancy,
                                           learned_carve, resolve_iso)
from dynamic_shells.milo.pivots import PivotSet, build_pivots
from dynamic_shells.milo.spec import MeshSpec
from dynamic_shells.milo.tets import marching_tetrahedra, triangulate
from dynamic_shells.rendering import ours

__all__ = ["MeshRun", "depth_agreement", "export_ply", "extract"]


@dataclass
class MeshRun:
    """One tetrahedralization and one occupancy, ready to be marched repeatedly. It pins the
    model it was built from: pivot indices, `num_gauss` and tau all refer to that cloud."""

    model: object
    pivots: PivotSet
    tets: Tensor
    carve: Carve | None
    spec: MeshSpec
    frames: list[int] = field(default_factory=list)  # the stretch is measured over these
    stretch: EdgeStretch | None = None  # keyed on pivot pairs of THESE tets
    components: SurfaceComponents | None = None  # set by `separate`: these tets' partition

    def ensure_stretch(self) -> EdgeStretch:
        """How far each edge of `tets` ever stretches over `frames`, measured once per run."""
        if self.stretch is None:
            self.stretch = pivot_edge_max_length(self.model, self.pivots, self.tets, self.frames)
        return self.stretch

    def _level(self, iso) -> float:
        return resolve_iso(self.spec.iso if iso is None else iso, self.model, self.carve,
                           self.pivots)

    def _march(self, level: float):
        return marching_tetrahedra(self.tets, level - self.carve.occupancy,
                                   num_verts=self.pivots.num_pivots)

    def separate(self, components: SurfaceComponents) -> MeshRun:
        """One Delaunay per component, the topology-less bucket dropped: no tet spans two
        clusters, so no face does. The occupancy is per pivot and carries over; the stretch does
        not, these tets having edges the global ones lack."""
        labels, drop = components.labels_and_drop(self.pivots.points.device)
        tets, _ = clustered_triangulate(self.pivots.points, labels, drop=drop,
                                        method=self.spec.delaunay)
        return replace(self, tets=tets, stretch=None, components=components)

    def recarve(self, views: list[tuple[int, Tensor, Tensor]], img_wh: tuple[int, int]) -> MeshRun:
        """Same pivots and tets, the occupancy re-derived over `views[::frame_stride]` (`views` the
        complete `[(t, w2c, K), ...]` list): the learned field when the checkpoint has one, else a
        carve."""
        used = views[:: max(int(self.spec.frame_stride), 1)]
        if has_learned_occupancy(self.model):
            carve = learned_carve(self.model, self.pivots)  # `used` still bounds the stretch
        else:
            carve = carve_occupancy(self.model, self.pivots, used, img_wh)
        return replace(self, carve=carve, frames=[t for t, _, _ in used], stretch=None)

    def build(self, iso: str | float | None = None,
              extra_meta: dict | None = None) -> tuple[MeshBinding, dict]:
        """March at `iso` (default `spec.iso`) and reduce to a binding.

        Clustered, the global surface is partitioned into its persistent components (as the
        training loop does) and the separated run is marched, uncut. If no component
        triangulates, it is the uncut global mesh, meta `cluster_fallback`.
        """
        spec, level, run, fallback = self.spec, self._level(iso), self, False
        if spec.cluster and self.components is None:
            comps = components_of(self._march(level), self.ensure_stretch(), self.pivots,
                                  spec.cluster_tolerance)[0]
            try:
                run = self.separate(comps)
            except ValueError as e:
                warnings.warn(f"{e}; falling back to the uncut global mesh", stacklevel=2)
                fallback = True
        sep = run.components is not None
        meta = {"n_pivots": spec.n_pivots, "std_factor": spec.std_factor, "iso": level,
                "tau": ours.knobs(self.model)["tau"], "carve_frames": self.carve.num_frames,
                "cluster": spec.cluster, "cluster_fallback": fallback,
                "edge_scale_tolerance": spec.cluster_tolerance if spec.cluster else None,
                "separated": sep, **(extra_meta or {})}
        start = time.perf_counter()
        binding, stats = build_binding(
            self.model, self.pivots, run.tets, level - self.carve.occupancy,
            stretch=run.ensure_stretch() if sep else None, inherit=run.components, meta=meta)
        stats.update(iso=level, seconds=time.perf_counter() - start)
        return binding, stats


@torch.no_grad()
def extract(model, views: list[tuple[int, Tensor, Tensor]], img_wh: tuple[int, int],
            spec: MeshSpec) -> MeshRun:
    """Pivots -> Delaunay -> occupancy: everything expensive, and nothing else."""
    pivots = build_pivots(model, n_pivots=spec.n_pivots, std_factor=spec.std_factor)
    tets = triangulate(pivots.points, spec.delaunay)
    return MeshRun(model, pivots, tets, None, spec).recarve(views, img_wh)


def export_ply(path: str, verts: Tensor, faces: Tensor, colors: Tensor | None) -> None:
    """One posed mesh through trimesh, `process=False` so nothing is merged."""
    import trimesh

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    trimesh.Trimesh(vertices=verts.detach().cpu().numpy(), faces=faces.detach().cpu().numpy(),
                    vertex_colors=None if colors is None else colors.detach().cpu().numpy(),
                    process=False).export(path)


@torch.no_grad()
def depth_agreement(mesh_depth: Tensor, gauss_depth: Tensor, mask: Tensor | None = None) -> dict:
    """How well a mesh depth map tracks the gaussian depth. `coverage` and `mesh_frac` are
    fractions of the mask when given (else the frame); a frame with no overlap gives NaN errors
    and 0 coverage, all five keys on every path."""
    both = (mesh_depth > 0) & (gauss_depth > 0)
    domain = mask if mask is not None else torch.ones_like(both)
    if mask is not None:
        both &= mask
    n_domain = max(int(domain.sum()), 1)
    if not bool(both.any()):
        nan = float("nan")
        return {"median_abs": nan, "p90_abs": nan, "bias": nan, "coverage": 0.0, "mesh_frac": 0.0}
    diff = (mesh_depth - gauss_depth)[both]
    err = diff.abs()
    return {"median_abs": float(err.median()), "p90_abs": float(torch.quantile(err, 0.9)),
            "bias": float(diff.median()), "coverage": float(int(both.sum()) / n_domain),
            "mesh_frac": float(int(((mesh_depth > 0) & domain).sum()) / n_domain)}
