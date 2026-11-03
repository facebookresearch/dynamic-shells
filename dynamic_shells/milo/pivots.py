# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Adapted from Gaussian Wrapping (extraction/pivots.py, regularization/normal_field.py).
"""Canonical pivots around each gaussian and their posing.

A pivot is a fixed offset in its gaussian's own frame, so posing the gaussian poses
the pivot: the tetrahedra are built once, canonically, and any frame is a gather.
"""
from dataclasses import dataclass

import numpy as np
import roma
import torch
import torch.nn.functional as F
from torch import Tensor

from dynamic_shells.core.poses import pose_at


@dataclass
class PivotSet:
    """Canonical pivots; `gauss` indexes the fg-then-bg concatenation of `compute_poses_all`."""

    points: Tensor  # (P, 3) canonical world position
    gauss: Tensor  # (P,) long
    offset: Tensor  # (P, 3) from the gaussian's centre, in ITS OWN frame
    scale: Tensor  # (P,) large-edge budget, 3 * max(scale) of its gaussian
    #: (P,) int8: 0 centre (resolve_iso's "auto" reads it), +1/-1 towards/away from the normal,
    #: 2 purely tangential (7 pivots only; the 9-pivot corners are all +/-1).
    kind: Tensor
    num_fg: int

    @property
    def num_pivots(self) -> int:
        return self.points.shape[0]

    def is_fg(self) -> Tensor:
        """(P,) bool: the pivot's gaussian is foreground. A scene that interleaves fg and bg rows (a stock D3DGS
        tracker's params.npz) sets the attribute `fg_rows` ((G,) bool per row, an attribute, not a dataclass field);
        without it, the rows below `num_fg` are fg (every scene this code trains)."""
        rows = getattr(self, "fg_rows", None)
        if rows is not None:
            return rows.to(self.gauss.device)[self.gauss]
        return self.gauss < self.num_fg


def require_normals(model, who: str) -> None:
    if not model.has_normals:
        raise ValueError(f"{who} places pivots along the learned normal field, which this model "
                         "lacks; train with --geometry.normal-field.w > 0 first")


def fg_mask(pivots: PivotSet) -> np.ndarray:
    """(P,) bool foreground mask."""
    return pivots.is_fg().cpu().numpy()


def normal_std(scales: Tensor, unit_normal_local: Tensor) -> Tensor:
    """(N,) std of each gaussian along its own-frame direction: `||S n||`, i.e. `sqrt(n^T Sigma n)`.

    Upstream's `|| S R^T d ||` for a world `d`; broadcasts, so (N, 1, 3) scales
    against (N, K, 3) directions gives the std along each.
    """
    return (scales * unit_normal_local).norm(dim=-1)


#: The 8 corners of the 9-pivot box, in upstream's order.
_CORNER_SIGNS = [(a, b, c) for a in (1, -1) for b in (1, -1) for c in (1, -1)]

#: `n_pivots`, upstream's set; each counts the centre.
PIVOT_COUNTS = (2, 3, 7, 9)


def local_normal_frame(unit_normal_local: Tensor) -> Tensor:
    """(N, 3, 3) right-handed orthonormal basis per gaussian, row 0 the normal.

    Upstream's world-space construction from the principal axes, which in the local
    frame are the identity basis; exactly equivalent since `R` preserves dot and
    cross products.
    """
    n = unit_normal_local
    # Upstream takes the SECOND of the two identity axes least aligned with the
    # normal; kept, so the bases agree axis for axis.
    pick = F.one_hot(n.abs().argsort(dim=-1)[:, 1], 3).to(n.dtype)
    a1 = F.normalize(pick - (pick * n).sum(-1, keepdim=True) * n, dim=-1, eps=1e-8)
    a2 = F.normalize(torch.linalg.cross(n, a1, dim=-1), dim=-1, eps=1e-8)
    return torch.stack([n, a1, a2], dim=1)


def _pivot_layout(unit: Tensor, scales: Tensor, n_pivots: int, std_factor: float):
    """The off-centre offsets and their `kind`, in the gaussians' own frames."""
    if n_pivots in (2, 3):
        step = (std_factor * normal_std(scales, unit))[:, None] * unit
        return ([step], [1]) if n_pivots == 2 else ([step, -step], [1, -1])

    frame = local_normal_frame(unit)
    # row i: `std_factor * sigma_i * axis_i`, the box's half-extent along axis i
    steps = std_factor * normal_std(scales[:, None, :], frame)[..., None] * frame
    if n_pivots == 7:
        return [s * steps[:, i] for i in range(3) for s in (1, -1)], [1, -1, 2, 2, 2, 2]
    corners = [sum(sign * steps[:, i] for i, sign in enumerate(signs)) for signs in _CORNER_SIGNS]
    return corners, [signs[0] for signs in _CORNER_SIGNS]


def unit_normals_local(normals: Tensor, scales: Tensor) -> Tensor:
    """(N, 3) unit normal per gaussian; a never-supervised (zero) one falls back to the thin axis.

    Otherwise its offsets would collapse onto the centre as exact duplicates, which
    Delaunay chokes on.
    """
    unit = F.normalize(normals, dim=-1, eps=1e-8)
    degenerate = unit.norm(dim=-1) < 0.5
    if bool(degenerate.any()):
        thin = thin_axis_local(scales).to(unit.dtype)
        unit = torch.where(degenerate[:, None], thin, unit)
    return unit


#: `--milo.pivot-frame`: what the pivot layout is oriented by. See :func:`pivot_unit`.
def thin_axis_local(scales: Tensor) -> Tensor:
    """(N, 3) one-hot of each gaussian's thinnest axis, upstream's `use_smallest_axis_as_normal`."""
    return F.one_hot(scales.argmin(dim=-1), 3).to(scales.dtype)


def pivot_offsets_local(unit: Tensor, scales: Tensor, n_pivots: int, std_factor: float):
    """(N, n_pivots, 3) differentiable offsets in each gaussian's own frame, plus their kinds.

    The CENTRE IS LAST: upstream's `enforce_occupied_centers` indexes `[:, -1]`.
    """
    offsets, kinds = _pivot_layout(unit, scales, n_pivots, std_factor)
    offsets = offsets + [torch.zeros_like(offsets[0])]
    return torch.stack(offsets, dim=1), kinds + [0]


@torch.no_grad()
def build_pivots(model, n_pivots: int = 2, std_factor: float = 3.0) -> PivotSet:
    """Canonical pivots around each gaussian, always including its centre, laid out around its learned normal.

    `n_pivots` is one of :data:`PIVOT_COUNTS`: 2 is the centre plus
    `+std_factor * sigma_n * n`, 3 adds `-n`, 7 an octahedron and 9 a box on the
    frame around the normal.
    """
    if n_pivots not in PIVOT_COUNTS:
        raise ValueError(f"n_pivots must be one of {PIVOT_COUNTS}, got {n_pivots}")
    require_normals(model, "build_pivots")
    if model.bg is None:
        raise ValueError("this model has no background")

    num_fg = model.num_fg_gaussians
    means, quats = pose_at(model, None)
    scales = model.get_scales_all()
    unit = unit_normals_local(model.get_normals_local_all(), scales)
    offset_nk3, kinds = pivot_offsets_local(unit, scales, n_pivots, std_factor)
    offset = offset_nk3.reshape(-1, 3)
    kind = torch.tensor(kinds, dtype=torch.int8, device=means.device).repeat(means.shape[0])
    gauss = torch.arange(means.shape[0], device=means.device).repeat_interleave(len(kinds))
    points = pose_offsets(means.repeat_interleave(len(kinds), dim=0),
                          quats.repeat_interleave(len(kinds), dim=0), offset)
    scale = (3.0 * scales.max(dim=-1).values).repeat_interleave(len(kinds))
    return PivotSet(points, gauss, offset, scale, kind, num_fg)


@torch.no_grad()
def pose_pivots(pivots: PivotSet, means: Tensor, quats: Tensor) -> Tensor:
    """(P, 3) pivots posed by one timestep of `compute_poses_all` (all G gaussians)."""
    g = pivots.gauss
    return pose_offsets(means[g], quats[g], pivots.offset)


def pose_offsets(means: Tensor, quats: Tensor, offset: Tensor) -> Tensor:
    """`means + R(quats) offset`, (..., 4) wxyz quats, leading dims broadcast. Every pivot
    posing goes through it."""
    rot = roma.unitquat_to_rotmat(roma.quat_wxyz_to_xyzw(quats))
    return means + torch.einsum("...ij,...j->...i", rot, offset)


def pivot_positions(means: Tensor, quats: Tensor, offset: Tensor) -> Tensor:
    """(N*K, 3) differentiable posed pivots from (N, 3) means, (N, 4) quats, (N, K, 3) offsets.

    Gaussian-major, to match `PivotSet.gauss`, which the cached tetrahedra index into.
    """
    return pose_offsets(means[:, None], quats[:, None], offset).reshape(-1, 3)
