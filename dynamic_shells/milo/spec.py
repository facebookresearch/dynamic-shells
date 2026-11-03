# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Which mesh to extract (`MeshSpec`, read off a run's cfg) and which stored mesh to trust
(`load_mesh`)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

from dynamic_shells.milo.binding import MeshBinding
from dynamic_shells.milo.occupancy import has_learned_occupancy

__all__ = ["MeshSpec", "describe_occupancy", "load_mesh", "run_info"]


@dataclass(frozen=True)
class MeshSpec:
    """Every extraction knob. `cluster_tolerance > 0` is the separated path (one Delaunay per
    persistent component, uncut); 0 is one global Delaunay."""

    n_pivots: int = 2
    std_factor: float = 3.0
    delaunay: str = "scipy"
    frame_stride: int = 1
    iso: str | float = "tau"
    cluster_tolerance: float = 0.0

    @property
    def cluster(self) -> bool:
        return self.cluster_tolerance > 0

    @classmethod
    def from_cfg(cls, cfg: dict) -> MeshSpec:
        """The mesh a run trained against, from its `cfg.yaml`: the learned field at the render's tau and the
        loop's stride over the frames the stretch is measured on."""
        m = cfg.get("milo") or {}
        return cls(n_pivots=int(m.get("n_pivots", 2)), std_factor=float(m.get("std_factor", 3.0)),
                   frame_stride=m.get("cluster_stride", 8),
                   cluster_tolerance=float(m.get("cluster_tolerance", 0.0) or 0.0))


def run_info(cfg: dict, model) -> dict:
    """What a run's cfg and checkpoint say about its mesh, for a UI to print."""
    kappa = MeshSpec.from_cfg(cfg).cluster_tolerance
    # Any mesh term's weight above 0 switches the loop on.
    trained = any(float(v) > 0 for term in (cfg.get("mesh") or {}).values()
                  for k, v in term.items() if k.startswith("w"))
    return {"trained": trained, "has_occupancy": has_learned_occupancy(model), "kappa": kappa}


def describe_occupancy(info: dict, spec: MeshSpec) -> str:
    """One line saying whether this is the run's own mesh: on a MILo-trained run a carved or
    differently clustered mesh is a different mesh, and nothing about it looks wrong."""
    if not info.get("has_occupancy"):
        return "carved occupancy (this run has no trained field)"
    trained, got = float(info.get("kappa", 0.0)), spec.cluster_tolerance
    if abs(got - trained) > 1e-9:
        how = f"kappa {got:g}" if got else "unclustered"
        was = f"kappa {trained:g}" if trained else "unclustered"
        return f"learned occupancy, but {how} -- this run was TRAINED {was}"
    shape = f"clustered at kappa {trained:g}, one Delaunay per cluster" if trained else "full mesh"
    return f"learned occupancy, {shape} -- this run's own mesh"


def load_mesh(run, name: str, device="cpu") -> MeshBinding:
    """`<run>/meshes/<name>.npz`, refused unless its meta names the checkpoint's step and a
    separated or unclustered mesh. A first-pass clustered mesh is one global Delaunay cut at
    kappa, torn where the cut fell; `cluster_fallback` marks the uncut global mesh the loop
    supervised when clustering failed, which loads with a warning."""
    path = Path(run.path) / "meshes" / f"{name}.npz"
    binding = MeshBinding.load(str(path), device=device)
    meta, step = binding.meta or {}, int(run.ckpt.get("global_step", 0))
    if not meta:
        raise ValueError(f"{path} has no meta, so nothing says which mesh it is; re-extract it")
    if meta.get("step") != step:
        raise ValueError(f"{path} is from step {meta.get('step')}, the checkpoint is at {step}; "
                         "re-extract it")
    if meta.get("cluster") and not meta.get("separated"):
        if not meta.get("cluster_fallback"):
            raise ValueError(f"{path} is clustered but not separated: a global Delaunay cut at "
                             f"kappa {meta.get('edge_scale_tolerance')}, not the mesh the loss "
                             "saw; re-extract it")
        warnings.warn(f"{path}: clustering failed, so this is the uncut global mesh",
                      stacklevel=2)
    return binding
