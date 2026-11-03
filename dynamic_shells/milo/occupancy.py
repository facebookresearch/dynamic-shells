# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Adapted from Gaussian Wrapping (pivot_based_mesh_extraction.py).
"""Per-pivot occupancy: the learned field, and the carve over time that re-anchors it."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from dynamic_shells.core.poses import for_each_pose
from dynamic_shells.milo.pivots import PivotSet, pose_pivots
from dynamic_shells.rendering import ours

__all__ = ["OCCUPANCY_CLAMP", "Carve", "carve_occupancy", "ensure_occupancy", "get_occupancy",
           "has_learned_occupancy", "has_occupancy", "learned_carve", "occupancy_all",
           "resolve_iso", "set_occupancy"]

#: A carved target is clamped to this band before its logit is taken, so a pivot that carved to
#: exactly 0 or 1 does not re-anchor to an infinite logit (upstream `mesh_in_the_loop.py:155`).
OCCUPANCY_CLAMP = (0.005, 0.995)


def has_occupancy(gp) -> bool:
    return "occupancy" in gp.params


def get_occupancy(gp) -> Tensor:
    """(N, n_pivots) in (0, 1); marching cuts `sdf = iso - occupancy`."""
    return torch.sigmoid(gp.params["occupancy"])


@torch.no_grad()
def ensure_occupancy(gp, n_pivots: int) -> bool:
    """Allocate the (N, n_pivots) logit at 0, re-allocating on a width change. True if it did.

    Occupancy 0.5 everywhere has no sign change, so the mesh stays empty until the first
    re-anchor from a carve.
    """
    if has_occupancy(gp) and gp.params["occupancy"].shape[1] == n_pivots:
        return False
    means = gp.params["means"]
    gp.params["occupancy"] = nn.Parameter(means.new_zeros(means.shape[0], int(n_pivots)))
    return True


@torch.no_grad()
def set_occupancy(gp, occupancy: Tensor) -> None:
    """Write an occupancy in (0, 1) into the logit in place, keeping the optimizer state."""
    p = occupancy.clamp(*OCCUPANCY_CLAMP)
    gp.params["occupancy"].data.copy_(torch.log(p) - torch.log1p(-p))


def occupancy_all(model) -> Tensor:
    """(N, n_pivots) over the fg-then-bg concatenation."""
    return torch.cat([get_occupancy(p) for p in model.parts()], dim=0)


def has_learned_occupancy(model) -> bool:
    return has_occupancy(model.fg)


@dataclass
class Carve:
    """Occupancy per pivot reduced over frames; `num_frames == 0` marks the learned field."""

    occupancy: Tensor  # (P,) in [0, 1]; free space is low
    seen: Tensor  # (P,) bool, inside at least one view
    first: Tensor  # (P,) the first view's occupancy alone (for inspection)
    num_frames: int
    seconds: float


@torch.no_grad()
def carve_occupancy(
    model,
    pivots: PivotSet,
    views: list[tuple[int, Tensor, Tensor]],
    img_wh: tuple[int, int],
    pose_chunk: int = 16,
) -> Carve:
    """`min_t (1 - T_t(pose_t(pivot)))` over `views = [(t, w2c, K), ...]`: space carving over time.

    Free space is certain and occupied space is not, so the min is a conservative outer bound
    (upstream's reduction, with frames in place of viewpoints). A pivot no view sees ends at 0,
    i.e. free (upstream's rule).
    """
    device = pivots.points.device
    W, H = int(img_wh[0]), int(img_wh[1])
    kernel_size = ours.knobs(model)["kernel_size"]
    scales, opacities = model.get_scales_all(), model.get_opacities_all()

    start = time.perf_counter()
    running = torch.ones(pivots.num_pivots, device=device)
    seen = torch.zeros(pivots.num_pivots, dtype=torch.bool, device=device)
    first = None

    def visit(j, means, quats):
        nonlocal first, seen
        _, w2c, K = views[j]
        points = pose_pivots(pivots, means, quats)
        occ, inside = ours.integrate(points, means, quats, scales, opacities, w2c, K, (W, H),
                                     kernel_size=kernel_size)
        # The kernel does return 1.0 where not inside, but only because of how it
        # initialises its buffer.
        occ = torch.where(inside, occ, torch.ones_like(occ))
        seen |= inside
        if first is None:
            first = occ.clone()
        torch.minimum(running, occ, out=running)

    for_each_pose(model, [t for t, _, _ in views], visit, pose_chunk, device)
    running = torch.where(seen, running, torch.zeros_like(running))
    return Carve(running, seen, running if first is None else first, len(views),
                 time.perf_counter() - start)


@torch.no_grad()
def learned_carve(model, pivots: PivotSet) -> Carve:
    """The trained field as a `Carve`: all `seen`, `first` the field itself."""
    if not has_learned_occupancy(model):
        raise ValueError("this run has no learned occupancy (it was not trained with the mesh "
                         "service)")
    occ = occupancy_all(model)
    expect = occ.shape[0] * occ.shape[1]
    if pivots.num_pivots != expect:
        raise ValueError(
            f"learned occupancy is {occ.shape[0]} x {occ.shape[1]} = {expect} pivots but this "
            f"pivot set has {pivots.num_pivots}. The field is gaussian-major over the WHOLE "
            f"scene, so it only lines up at n_pivots {occ.shape[1]}."
        )
    flat = occ.reshape(-1).float()
    return Carve(flat, torch.ones_like(flat, dtype=torch.bool), flat, 0, 0.0)


def resolve_iso(spec: str | float, model, carve: Carve, pivots: PivotSet) -> float:
    """The occupancy level the surface is cut at: a number, "tau" (the rendered depth's own
    isosurface, so mesh and render agree by construction) or "auto" (the median occupancy at the
    centre pivots, upstream's median SDF at depth points)."""
    if isinstance(spec, (int, float)):
        return float(spec)
    if spec == "tau":
        return ours.knobs(model)["tau"]
    if spec == "auto":
        centres = carve.occupancy[pivots.kind == 0]
        return float(centres.median()) if centres.numel() else ours.knobs(model)["tau"]
    raise ValueError(f"iso must be 'tau', 'auto' or a number, got {spec!r}")
