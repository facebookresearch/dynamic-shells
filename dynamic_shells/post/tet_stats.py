# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Tetrahedron statistics (the paper's "Validity" and "Tetrahedron quality of the raw input"): the shares of nearly
flat and of inverted tetrahedra, at the reference configuration and posed at every frame.

- flat: signed volume below `FLAT` (5 %) of a regular tetrahedron's with the same RMS edge length
  (`tets.signed_quality` < 0.05; inverted ones included, as the text's "signed volume below"); `flat_abs` is the
  loop's own stat (|q| < 0.05); `flat_pos` the paper's "nearly flat" (0 < q < 0.05: inverted ones counted apart);
- inverted: signed volume not positive (q <= 0, the text's); `inverted_strict` q < 0. Every tet is wound positive on
  the points it was built from (`tets.orient`), so in the reference configuration only a degenerate tet (zero volume:
  coplanar pivots) or one built elsewhere counts.
Each over all tets, the moving ones (a corner on a fg gaussian, the paper's) and those carrying a surface face (a
sign change of the occupancy level among their corners), at the reference configuration, per frame (mean and worst
frame), pooled over tets and frames (= the frame mean: one tet set), and per tet over the sequence (`ever_*`: at
some frame). The shape energy (`losses/mesh/jacobian.shape`, AMIPS on the unit-RMS tet) as quantiles.

Two tetrahedralizations:
- `shells`: ours, the per-cluster tets a shell update builds on the run's final state (`milo.loop.Mesh.rebuild`
  itself, its clustering over every frame), which the live mesh is marched from;
- `raw`: the pivots of the raw gaussians (`raw_pivots`: each gaussian's learned normal, or its shortest axis
  without one or with `axis="shortest"`) in the reference configuration, one Delaunay, no tearing (`split` "off"; or
  per part, "separate");
- `raw_torn` (`raw_torn_tets`): the same Delaunay torn with the tearing criterion at the shells' kappa, untrained: an
  edge survives if it stays within kappa x (s_a + s_b) at every frame (the criterion `clustering.surface_components`
  applies to the edges hosting surface vertices; the raw input has no occupancy, hence no surface, so every edge is
  tested), clusters = connected components of the surviving edges, one Delaunay per cluster (`clustered_triangulate`;
  clusters under 4 pivots carry no tet). Only tets inside clusters count, as for the shells.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

from dynamic_shells.core.poses import pose_at
from dynamic_shells.milo.pivots import (PivotSet, pivot_offsets_local, pose_offsets, pose_pivots, thin_axis_local,
                                        unit_normals_local)
from dynamic_shells.milo.tets import FLAT, mean_sq_edge, signed_quality, triangulate, triangulate_split

__all__ = ["QUANTILES", "ParamsShellScene", "raw_pivots", "raw_tets", "raw_torn_tets", "shell_tets", "tet_quality"]

QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
#: `losses/mesh/jacobian`'s DELTA and regular tet, copied: post may not import losses.
DELTA = 0.05
W_INV = torch.linalg.inv(torch.tensor([[1.0, 0.5, 0.5],
                                       [0.0, math.sqrt(3.0) / 2.0, math.sqrt(3.0) / 6.0],
                                       [0.0, 0.0, math.sqrt(2.0 / 3.0)]], dtype=torch.float64))


def shape(v: Tensor) -> Tensor:
    """(..., 4, 3) corners -> (...): the paper's E_shape, `tr(S^T S) / h(det S)^(2/3) - 3` at unit RMS edge
    (`losses/mesh/jacobian.shape`, forward only)."""
    l2 = mean_sq_edge(v)
    d = (v[..., 1:, :] - v[..., :1, :]).transpose(-1, -2) / l2.clamp_min(1e-24).sqrt()[..., None, None]
    S = d @ W_INV.to(v)
    det = (S[..., 0, :] * torch.linalg.cross(S[..., 1, :], S[..., 2, :], dim=-1)).sum(-1)
    r = torch.hypot(det, torch.full_like(det, 2.0 * DELTA))
    h = torch.where(det >= 0, 0.5 * (det + r), 2.0 * DELTA * DELTA / (r - det))
    e = (S * S).sum((-1, -2)) / h.pow(2.0 / 3.0) - 3.0
    return torch.where(l2 > 1e-24, e, 3.0 * DELTA ** (-2.0 / 3.0) - 3.0)


class _Part:
    def __init__(self, occupancy: Tensor):
        self.params = {"occupancy": occupancy}


class ParamsShellScene:
    """A scene read from saved params (D3DGS's view `ParamsScene`: fg rows first, no parts) plus its learned
    occupancy logits ((G, n_pivots), the params.npz `occupancy`), as `Mesh.rebuild` reads a scene: fg/bg parts that
    carry the occupancy; everything else is the wrapped scene's."""

    def __init__(self, scene, occupancy: Tensor):
        if not getattr(scene, "fg_first", True):
            raise ValueError("the saved scene interleaves fg and bg rows: no mesh binds to it")
        n = int(scene.num_fg_gaussians)
        self._scene = scene
        self.fg, self.bg = _Part(occupancy[:n]), _Part(occupancy[n:])

    def parts(self):
        return [self.fg, self.bg]

    def get_normals_local_all(self):
        """(G, 3) each gaussian's learned normal in its own frame, as the refine's scene returns it: the saved
        field (direction x confidence)."""
        n = self._scene.normals
        if n is None:
            raise ValueError("the saved scene has no learned normals")
        return n

    def __getattr__(self, name):
        return getattr(self.__dict__["_scene"], name)


class _Frames:
    """The camera cache as `Mesh.rebuild`'s clustering reads it: one view per frame."""

    img_wh = (1, 1)

    def __init__(self, frames):
        self.frames = [int(t) for t in frames]

    def __len__(self):
        return len(self.frames)

    def views(self, stride=1):
        return [(t, None, None) for t in self.frames][::max(int(stride), 1)]


@torch.no_grad()
def shell_tets(model, milo_cfg: dict, frames) -> tuple[PivotSet, Tensor, Tensor, dict]:
    """Ours: the shells a shell update on the run's final state builds (`Mesh.rebuild`, no carve: the learned
    occupancy as trained), the clustering's stretch over `frames`. -> (pivots, (T, 4) tets, (P,) occupancy level
    sdf = iso - occupancy, the rebuild's stats)."""
    from dynamic_shells.milo.loop import Mesh
    from dynamic_shells.milo.occupancy import occupancy_all
    from dynamic_shells.milo.pivots import build_pivots

    fields = {f for f in Mesh.Cfg.__dataclass_fields__}
    cfg = Mesh.Cfg(**{k: v for k, v in (milo_cfg or {}).items() if k in fields})
    cfg = Mesh.Cfg(**{**cfg.__dict__, "cluster_stride": 1})
    m = Mesh(cfg)
    m.cameras, m.live_path = _Frames(frames), None
    m.field_untrained, m.next_reanchor = False, 1 << 62  # the learned field, never re-carved
    stats = m.rebuild(model, 0)
    if m.tets is None:
        raise RuntimeError("the shell update built no tets")
    pivots = build_pivots(model, cfg.n_pivots, cfg.std_factor)
    sdf = m.iso(model) - occupancy_all(model).reshape(-1).to(pivots.points.device)
    return pivots, m.tets.long(), sdf, {k: float(v) for k, v in stats.items()}


@torch.no_grad()
def raw_pivots(model, n_pivots: int = 2, std_factor: float = 3.0, axis: str = "auto") -> tuple[PivotSet, str]:
    """`pivots.build_pivots` on any gaussians: the learned normal (`axis` "auto" with a normal field, or "normal"),
    else each gaussian's shortest axis ("shortest", or "auto" without one). -> (pivots, the axis used)."""
    has = bool(getattr(model, "has_normals", False))
    if axis == "normal" and not has:
        raise ValueError("this model has no learned normals")
    use = "normal" if (axis == "normal" or (axis == "auto" and has)) else "shortest"
    means, quats = pose_at(model, None)
    scales = model.get_scales_all()
    unit = unit_normals_local(model.get_normals_local_all(), scales) if use == "normal" else thin_axis_local(scales)
    off, kinds = pivot_offsets_local(unit, scales, n_pivots, std_factor)
    k = len(kinds)
    offset = off.reshape(-1, 3)
    gauss = torch.arange(means.shape[0], device=means.device).repeat_interleave(k)
    points = pose_offsets(means.repeat_interleave(k, 0), quats.repeat_interleave(k, 0), offset)
    kind = torch.tensor(kinds, dtype=torch.int8, device=means.device).repeat(means.shape[0])
    scale = (3.0 * scales.max(dim=-1).values).repeat_interleave(k)
    # a stock D3DGS tracker stores fg and bg interleaved (its view's `fg_first` False): label by the rows themselves
    piv = PivotSet(points, gauss, offset, scale, kind, model.num_fg_gaussians)
    if not getattr(model, "fg_first", True):
        piv.fg_rows = ~model.bg_rows.to(means.device)
    return piv, use


@torch.no_grad()
def raw_tets(pivots: PivotSet, split: str = "off") -> Tensor:
    """One Delaunay of the pivots in the reference configuration ("off"), or one per part ("separate"); qhull's point
    at infinity dropped."""
    if split == "off":
        t = triangulate(pivots.points)
    else:
        t = triangulate_split(pivots.points, pivots.is_fg(), split)
    return t[(t < pivots.num_pivots).all(1)].long()


@torch.no_grad()
def raw_torn_tets(model, pivots: PivotSet, frames, tolerance: float = 1.0, split: str = "off") -> tuple[Tensor, dict]:
    """`raw_tets` torn at `tolerance` (kappa) over `frames`, untrained (module doc, `raw_torn`). -> ((T, 4) tets,
    stats: global tets, edges kept, clusters, clusters with tets, pivots in them)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from dynamic_shells.milo.clustering import clustered_triangulate, pivot_edge_max_length

    tets_g = raw_tets(pivots, split)
    P = pivots.num_pivots
    st = pivot_edge_max_length(model, pivots, tets_g, [int(t) for t in frames])
    a, b = st.key // P, st.key % P
    scale = pivots.scale.to(st.max_len)
    keep = st.max_len <= float(tolerance) * (scale[a] + scale[b])
    ka, kb = a[keep].cpu().numpy(), b[keep].cpu().numpy()
    g = coo_matrix((np.ones(ka.size, dtype=np.int8), (ka, kb)), shape=(P, P))
    n, lab = connected_components(g, directed=False)
    labels = torch.as_tensor(lab, dtype=torch.long, device=pivots.points.device)
    tets, skipped = clustered_triangulate(pivots.points, labels)
    sizes = np.bincount(lab, minlength=n)
    with_tets = sizes >= 4
    info = {"tets_global": int(tets_g.shape[0]), "edges": int(keep.numel()), "edges_kept": float(keep.float().mean()),
            "kappa": float(tolerance), "split": split, "clusters": int(n), "clusters_with_tets": int(with_tets.sum()),
            "clusters_skipped": len(skipped), "pivots_in_clusters": float(sizes[with_tets].sum() / max(P, 1))}
    return tets.long(), info


def _quantiles(x: Tensor, cap: int = 2_000_000) -> dict:
    x = x[torch.isfinite(x)].float()
    if x.numel() > cap:
        x = x[torch.randperm(x.numel(), device=x.device)[:cap]]
    if not x.numel():
        return {}
    q = torch.quantile(x, torch.tensor(QUANTILES, device=x.device))
    return {f"q{int(round(100 * a)):02d}": float(v) for a, v in zip(QUANTILES, q)} | {"mean": float(x.mean())}


@torch.no_grad()
def tet_quality(model, pivots: PivotSet, tets: Tensor, frames, pose_fn=None, sdf: Tensor | None = None,
                chunk: int = 2_000_000, per_frame: bool = True) -> dict:
    """The statistics of the module doc for the (T, 4) `tets` over `pivots`, at the reference configuration and at
    every frame of `frames` (posed by `pose_fn(t)` -> (means, quats), default `pose_at`). `sdf` (P,) adds the
    surface set."""
    dev = pivots.points.device
    tets = tets.to(dev).long()
    T = tets.shape[0]
    pose_fn = pose_fn or (lambda t: pose_at(model, t, dev))
    sets = {"all": torch.ones(T, dtype=torch.bool, device=dev),
            "moving": pivots.is_fg()[tets].any(1)}
    if sdf is not None:
        pos = (sdf.to(dev)[tets] > 0).sum(1)
        sets["surface"] = (pos > 0) & (pos < 4)

    def quality(points: Tensor) -> tuple[Tensor, Tensor]:
        q, e = torch.empty(T, device=dev), torch.empty(T, device=dev)
        for i in range(0, T, chunk):  # float64: a sliver's sign is not float32 noise
            v = points[tets[i:i + chunk]].double()
            q[i:i + chunk] = signed_quality(v).float()
            e[i:i + chunk] = shape(v).float()
        return q, e

    def shares(q: Tensor) -> dict:
        return {name: {"flat": float((q[s] < FLAT).float().mean()) if bool(s.any()) else None,
                       "flat_abs": float((q[s].abs() < FLAT).float().mean()) if bool(s.any()) else None,
                       "flat_pos": float(((q[s] > 0) & (q[s] < FLAT)).float().mean()) if bool(s.any()) else None,
                       "inverted": float((q[s] <= 0).float().mean()) if bool(s.any()) else None,
                       "inverted_strict": float((q[s] < 0).float().mean()) if bool(s.any()) else None}
                for name, s in sets.items()}

    q0, e0 = quality(pivots.points)
    out = {"tets": T, "counts": {k: int(v.sum()) for k, v in sets.items()}, "reference": shares(q0),
           "shape_reference": {k: _quantiles(e0[s]) for k, s in sets.items()}}
    ever_inv = torch.zeros(T, dtype=torch.bool, device=dev)
    ever_flat = torch.zeros(T, dtype=torch.bool, device=dev)
    ever_flat_pos = torch.zeros(T, dtype=torch.bool, device=dev)
    rows, e_pool = [], {k: [] for k in sets}
    frames = [int(t) for t in frames]
    for t in frames:
        q, e = quality(pose_pivots(pivots, *pose_fn(t)))
        ever_inv |= q <= 0
        ever_flat |= q < FLAT
        ever_flat_pos |= (q > 0) & (q < FLAT)
        rows.append({"t": t, **{f"{k}_{m}": v[m] for k, v in shares(q).items() for m in ("flat", "flat_pos", "inverted")}})
        for k, s in sets.items():  # a sample of each frame's energies for the pooled quantiles
            es = e[s]
            if es.numel() > 200_000:
                es = es[torch.randint(es.numel(), (200_000,), device=dev)]
            e_pool[k].append(es)
    seq = {}
    for k, s in sets.items():
        if not bool(s.any()) or not rows:
            continue
        d = {}
        for m in ("flat", "flat_pos", "inverted"):
            vals = np.array([r[f"{k}_{m}"] for r in rows], dtype=np.float64)
            d[f"{m}_mean"] = float(vals.mean())  # = pooled over tets and frames (one tet set)
            d[f"{m}_max"] = float(vals.max())
            d[f"{m}_argmax"] = frames[int(vals.argmax())]
        d["ever_inverted"] = float(ever_inv[s].float().mean())
        d["ever_flat"] = float(ever_flat[s].float().mean())
        d["ever_flat_pos"] = float(ever_flat_pos[s].float().mean())
        seq[k] = d
    out["frames"] = {"n": len(frames), "first": frames[0] if frames else None, "last": frames[-1] if frames else None}
    out["sequence"] = seq
    out["shape_frames"] = {k: _quantiles(torch.cat(v)) for k, v in e_pool.items() if v}
    if per_frame:
        out["per_frame"] = rows
    out["definition"] = {"flat": f"signed_quality < {FLAT} (signed volume below {FLAT:.0%} of a regular tet's at the "
                                 "same RMS edge; inverted included)", "flat_abs": f"|signed_quality| < {FLAT}",
                         "flat_pos": f"0 < signed_quality < {FLAT} (the paper's nearly flat; inverted counted apart)",
                         "inverted": "signed volume <= 0", "inverted_strict": "signed volume < 0", "moving": "a corner on a fg gaussian",
                         "surface": "the occupancy level crosses the tet (it carries a marched face)"}
    return out


def nan_to_none(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x
