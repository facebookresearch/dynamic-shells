# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Adapted from Gaussian Wrapping (extraction/mesh.py).
"""The mesh as a re-posable binding."""

from __future__ import annotations

import ast
import json
import os
from dataclasses import InitVar, dataclass

import numpy as np
import torch
from torch import Tensor

from dynamic_shells.milo.clustering import EdgeStretch, SurfaceComponents
from dynamic_shells.milo.pivots import PivotSet, fg_mask, pose_offsets
from dynamic_shells.milo.tets import MarchedSurface, marching_tetrahedra

__all__ = ["FRAME_VERTS_FORMAT", "MESH_FORMAT_VERSION", "MeshBinding", "build_binding"]

#: `meshes/*.npz` format. Bump and refuse older files rather than misread them; optional
#: additive keys (`vert_cluster`, meta fields) do not bump it.
MESH_FORMAT_VERSION = 1
#: The format of a mesh that stores its vertices per frame (`frame_verts`, e.g. `milo/taubin.py`): a v1 reader refuses
#: it, so none can pose the rule in its place and show the unsmoothed mesh.
FRAME_VERTS_FORMAT = 2


@dataclass
class MeshBinding(MarchedSurface):
    """A mesh stored as a rule: vertex = the point `weight` of the way along pivot `edge`, pivot =
    `pivot_offset` in gaussian `pivot_gauss`'s own frame, so one triangulation poses to any frame.

    `pivot_gauss` indexes the fg-then-bg concatenation of the full-density model it came from;
    check `num_fg`/`num_gauss` against the cloud before use (a strided snapshot has other indices).
    """

    pivot_gauss: Tensor  # (P,) long into the fg-then-bg concatenation
    pivot_offset: Tensor  # (P, 3) local-frame offset
    num_fg: int
    num_gauss: int
    vert_colors: Tensor | None = None  # (V, 3) uint8
    vert_cluster: Tensor | None = None  # (V,) label on the separated path; -1 = outvoted component
    vert_stretch: Tensor | None = None  # (V,) the hosting edge's max length over frames / budget
    meta: dict | None = None
    #: (T, V, 3) optional constructor input for a mesh with per-frame vertices. InitVar keeps it out of the dataclass
    #: fields, so a format-1 mesh's `asdict` record is unchanged; `__post_init__` stores it as an instance attribute.
    frame_verts: InitVar[Tensor | None] = None
    #: (F,) bool optional constructor input: the foreground faces, when a post step records them (qslim). InitVar for
    #: the same reason.
    fg_faces: InitVar[Tensor | None] = None
    #: (F,) long optional constructor input: each face's cluster label (its corners share one), recorded by a post step
    #: that makes new faces (qslim) so readers need not derive it. InitVar for the same reason.
    face_label: InitVar[Tensor | None] = None

    def __post_init__(self, frame_verts, fg_faces, face_label):
        self.frame_verts = frame_verts
        self.fg_faces = fg_faces
        self.face_label = face_label

    @property
    def num_pivots(self) -> int:
        return self.pivot_gauss.shape[0]

    def pose(self, means: Tensor, quats: Tensor) -> Tensor:
        """(V, 3) vertices for one posing `compute_poses_all(ts)[:, i]` of all gaussians."""
        if self.frame_verts is not None:
            raise ValueError("this mesh stores its vertices per frame: use verts_at(model, t)")
        if means.shape[0] != self.num_gauss:
            raise ValueError(
                f"this mesh is bound to {self.num_gauss} gaussians, got {means.shape[0]}. It was "
                "extracted from a full-density checkpoint; a strided snapshot cannot pose it."
            )
        g = self.pivot_gauss
        return self.positions(pose_offsets(means[g], quats[g], self.pivot_offset))

    def fg_verts(self) -> Tensor:
        """(V,) bool: the vertex's pivot edge has a pivot on a fg gaussian (moves with the foreground)."""
        return (self.pivot_gauss[self.edge] < self.num_fg).any(1)

    def verts_at(self, model, t: int, device=None) -> Tensor:
        """(V, 3) the mesh at frame `t` of `model`: the stored `frame_verts[t]`, else the rule posed by
        `core.poses.mesh_pose_at` (what every mesh consumer poses)."""
        if self.frame_verts is None:
            from dynamic_shells.core.poses import mesh_pose_at

            return self.pose(*mesh_pose_at(model, t, device))
        if t is None or not 0 <= int(t) < self.frame_verts.shape[0]:
            raise ValueError(f"frame {t}: this mesh stores frames 0..{self.frame_verts.shape[0] - 1} (no canonical pose)")
        return self.frame_verts[int(t)].to(device or self.faces.device)

    def cluster_sizes(self) -> dict:
        """`{cluster_verts, cluster_faces}`, each label (str) -> count; {} without labels."""
        if self.vert_cluster is None:
            return {}
        out = {}
        # A face's corners share one label: no marched edge spans two clusters.
        for key, lab in (("cluster_verts", self.vert_cluster),
                         ("cluster_faces", self.vert_cluster[self.faces[:, 0]])):
            u, n = torch.unique(lab, return_counts=True)
            out[key] = dict(zip(map(str, u.tolist()), n.tolist()))
        return out

    def save(self, path: str) -> None:
        """Write-then-rename npz. The meta is JSON: `cluster`/`separated` default to whether the
        vertices carry cluster labels (only the separated path labels them), then the caller's
        meta, then `cluster_sizes`."""
        labelled = self.vert_cluster is not None
        meta = {"cluster": labelled, "separated": labelled, **(self.meta or {}),
                **self.cluster_sizes()}
        arrays = {
            "version": np.int32(MESH_FORMAT_VERSION if self.frame_verts is None else FRAME_VERTS_FORMAT),
            "edge": self.edge.cpu().numpy().astype(np.int32),
            "weight": self.weight.cpu().numpy().astype(np.float32),
            "faces": self.faces.cpu().numpy().astype(np.int32),
            "pivot_gauss": self.pivot_gauss.cpu().numpy().astype(np.int32),
            "pivot_offset": self.pivot_offset.cpu().numpy().astype(np.float32),
            "num_fg": np.int64(self.num_fg),
            "num_gauss": np.int64(self.num_gauss),
            "meta": np.array(json.dumps(meta, default=lambda x: x.tolist())),
        }
        for k, dtype in (("vert_colors", np.uint8), ("vert_stretch", np.float32),
                         ("vert_cluster", np.int32), ("frame_verts", np.float32), ("fg_faces", np.bool_),
                         ("face_label", np.int32)):
            if getattr(self, k) is not None:
                arrays[k] = getattr(self, k).cpu().numpy().astype(dtype)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp.npz"
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
        os.replace(tmp, path)

    @staticmethod
    def load(path: str, device="cpu") -> MeshBinding:
        """Read a mesh npz of format v1 or v2. A `meta` stored as `repr(meta)` is read by `ast.literal_eval`;
        it may lack `cluster`, `separated` and the cluster sizes."""
        with np.load(path, allow_pickle=False) as data:
            got = int(data["version"]) if "version" in data else 0
            if got not in (MESH_FORMAT_VERSION, FRAME_VERTS_FORMAT):
                raise ValueError(f"{path} is mesh format v{got}, this build reads "
                                 f"v{MESH_FORMAT_VERSION} and v{FRAME_VERTS_FORMAT}; re-extract it")
            if (got == FRAME_VERTS_FORMAT) != ("frame_verts" in data.files):
                raise ValueError(f"{path}: format v{got} {'without' if got == FRAME_VERTS_FORMAT else 'with'} "
                                 "frame_verts")
            d = {k: data[k] for k in data.files}

        def t(k, dtype=None):
            return torch.as_tensor(d[k], dtype=dtype, device=device)

        def opt(k, dtype=None):
            return t(k, dtype) if k in d else None

        if "frame_verts" in d and d["frame_verts"].shape[1:] != (len(d["edge"]), 3):
            raise ValueError(f"{path}: frame_verts {d['frame_verts'].shape}, the mesh has {len(d['edge'])} vertices")
        return MeshBinding(
            edge=t("edge", torch.long), weight=t("weight", torch.float32),
            faces=t("faces", torch.long), pivot_gauss=t("pivot_gauss", torch.long),
            pivot_offset=t("pivot_offset", torch.float32),
            num_fg=int(d["num_fg"]), num_gauss=int(d["num_gauss"]),
            vert_colors=opt("vert_colors"), vert_cluster=opt("vert_cluster", torch.long),
            vert_stretch=opt("vert_stretch", torch.float32),
            meta=_parse_meta(str(d["meta"])) if "meta" in d else None,
            fg_faces=opt("fg_faces", torch.bool), face_label=opt("face_label", torch.long),
            frame_verts=opt("frame_verts", torch.float32),
        )


def _parse_meta(s: str) -> dict:
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return ast.literal_eval(s)


@torch.no_grad()
def build_binding(
    model,
    pivots: PivotSet,
    tets: Tensor,
    sdf: Tensor,
    stretch: EdgeStretch | None = None,
    inherit: SurfaceComponents | None = None,
    meta: dict | None = None,
) -> tuple[MeshBinding, dict]:
    """March `sdf` (P,) over the canonical `tets` and reduce the surface to a binding.

    `stretch` with `inherit` is the separated path: tets from `clustered_triangulate` over the
    partition `inherit`, whose labels are read, not re-derived, and nothing is cut.
    """
    if (stretch is None) != (inherit is None):
        raise ValueError("stretch and inherit go together (the separated path); cutting the "
                         "global Delaunay by stretch alone is not supported")
    surf = marching_tetrahedra(tets, sdf, num_verts=pivots.num_pivots)
    stats = {"raw_verts": surf.num_verts, "raw_faces": surf.num_faces}
    if surf.num_faces == 0:
        raise ValueError(
            "marching tetrahedra produced no faces: no tetrahedron has corners on both sides of "
            "the isosurface. Check the occupancy histogram: everything carved away or nothing did."
        )

    weight, device = surf.weight, tets.device
    vert_cluster = vert_stretch = None
    if inherit is not None:
        # No cut: re-applying the edge budget to a per-cluster surface only tears it into ragged holes.
        label = torch.as_tensor(inherit.pivot_label, dtype=torch.long, device=device)[surf.edge]
        if not bool((label[:, 0] == label[:, 1]).all()):
            raise ValueError(
                f"{int((label[:, 0] != label[:, 1]).sum())} marched edges span two clusters, so "
                "these tets did not come from clustered_triangulate over this partition. "
                "Inheriting the labels would be silently wrong; re-cluster instead."
            )
        vert_cluster = label[:, 0]
        vert_stretch = stretch.of(surf.edge) / pivots.scale[surf.edge].sum(dim=1).clamp_min(1e-12)
        stats["cluster"] = inherit
        stats.update(inherit.summary(fg_mask(pivots)), kept_verts=1.0, inherited=True,
                     kept_faces=1.0)

    faces, used_v = _compact(surf.faces, surf.num_verts)
    edge, weight = surf.edge[used_v], weight[used_v]
    edge, used_p = _compact(edge, pivots.num_pivots)

    colors = model.get_colors_all()[pivots.gauss[used_p]]
    vert_colors = (MarchedSurface(edge, weight, faces).interpolate(colors)
                   .clamp(0, 1).mul(255).round().to(torch.uint8))
    binding = MeshBinding(
        edge=edge, weight=weight, faces=faces, pivot_gauss=pivots.gauss[used_p],
        pivot_offset=pivots.offset[used_p], num_fg=pivots.num_fg, num_gauss=model.num_gaussians,
        vert_colors=vert_colors,
        vert_cluster=None if vert_cluster is None else vert_cluster[used_v],
        vert_stretch=None if vert_stretch is None else vert_stretch[used_v],
        meta=meta,
    )
    # `used_pivots` indexes the PivotSet passed in, relating vertices back to the carve.
    stats.update(verts=binding.num_verts, faces=binding.num_faces, pivots=binding.num_pivots,
                 used_pivots=used_p)
    return binding, stats


def _compact(index: Tensor, num: int) -> tuple[Tensor, Tensor]:
    """Renumber `index` to only the entries it uses. Returns (new, used)."""
    used = torch.zeros(num, dtype=torch.bool, device=index.device)
    used[index.reshape(-1)] = True
    remap = torch.full((num,), -1, dtype=torch.long, device=index.device)
    kept = torch.where(used)[0]
    remap[kept] = torch.arange(kept.numel(), device=index.device)
    return remap[index], kept
