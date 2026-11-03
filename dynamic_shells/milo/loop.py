# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Adapted from Gaussian Wrapping (regularization/regularizer/mesh_in_the_loop.py).
"""milo: MILo's mesh in the loop.

Only the tets are cached. Every active step marches `iso - occupancy` over them, poses the
surface per sampled view and hands it to the `global` then `view` stage mesh terms through
`ctx.mesh` (`ctx.mesh.view` per view). The tets and the occupancy anchor are rebuilt on their
own cadences and after every control round, which reorders the pivots they index.
"""

import os
from dataclasses import dataclass, replace
from functools import cached_property, partial
from types import SimpleNamespace as NS
from typing import Literal

import numpy as np
import torch
from loguru import logger as guru
from torch import Tensor

from dynamic_shells.milo import raster
from dynamic_shells.milo.binding import build_binding
from dynamic_shells.milo.clustering import (
    SurfaceComponents,
    clustered_triangulate,
    components_of,
    pivot_edge_max_length,
)
from dynamic_shells.milo.occupancy import (
    carve_occupancy,
    ensure_occupancy,
    occupancy_all,
    set_occupancy,
)
from dynamic_shells.milo.pivots import (
    PIVOT_COUNTS,
    build_pivots,
    pivot_offsets_local,
    pivot_positions,
    pose_offsets,
    require_normals,
    unit_normals_local,
)
from dynamic_shells.milo.tets import FLAT, marching_tetrahedra, signed_quality, triangulate, triangulate_split
from dynamic_shells.plugin.ctx import low_memory, trainer_member
from dynamic_shells.plugin.module import Module, flag, register
from dynamic_shells.core import freeze
from dynamic_shells.core.poses import pose_at
from dynamic_shells.rendering import ours
from dynamic_shells.shared.sampling import sample_views
from dynamic_shells.shared.step import step_inputs

#: `--milo.freeze-clusters`' row buffer on each part: (N, n_pivots) long cluster labels, -1 dropped.
FROZEN = "_milo_cluster"

TARGETS = ("query_tracks_2d", "target_ts", "target_w2cs", "target_Ks", "target_tracks_2d",
           "target_visibles", "target_confidences")


def term_loss(term, ctx) -> Tensor:
    return term.loss(ctx)[0]


class StepPivots:
    """One step's live pivots, each posed once and shared by every mesh term: the (P, 3) canonical ones and the
    (B, P, 3) ones at the batch's frames, Gaussian-major (pivot `g * K + k`, the index the tetrahedra hold). A term
    gathers its tets' corners from them, so the rotations are kept once per pivot for the backward, not once per
    tet corner."""

    def __init__(self, model, means: Tensor, quats: Tensor, offsets: Tensor):
        self.model, self.means, self.quats, self.offsets = model, means, quats, offsets

    @cached_property
    def canonical(self) -> Tensor:
        return pivot_positions(*pose_at(self.model, None), self.offsets)

    @cached_property
    def posed(self) -> Tensor:
        return pose_offsets(self.means[:, :, None], self.quats[:, :, None], self.offsets[None]).flatten(1, 2)

    def at(self, i: int) -> Tensor:
        """(P, 3) at batch frame `i`: a row of `posed` if a term already posed every frame."""
        if "posed" in self.__dict__:
            return self.posed[i]
        return pivot_positions(self.means[i], self.quats[i], self.offsets)


@dataclass
class PriorBatch:
    """The prior terms' external targets, batch-major, as the trainer holds them; None where the
    upstream has none (D3DGS: no mono depth, normals or tracks, which only SoM-only terms read)."""

    masks: Tensor
    depths: Tensor | None
    depth_masks: Tensor
    normals: Tensor | None
    ts: Tensor
    num_frames: int
    query_tracks_2d: list | None
    target_ts: list | None
    target_w2cs: list | None
    target_Ks: list | None
    target_tracks_2d: list | None
    target_visibles: list | None
    target_confidences: list | None


@register
class Mesh(Module):
    """MILo mesh in the loop: pivots, canonical tets, per-view posing (+ occupancy/carve, live.npz)"""

    name, order = "milo", 1200
    service = True
    requires = ("shared.camera_cache", "rendering.ours")
    lrs = {"fg.occupancy": 1e-2, "bg.occupancy": 5e-2}

    @dataclass
    class Cfg:
        num_views: int = 1
        n_pivots: int = 2
        std_factor: float = 3.0
        rebuild_every: int = 500
        reanchor_every: int = 500
        reanchor_ema: float = 0.9
        min_carve_frames: int = 32
        cluster_tolerance: float = 1.0  # kappa (> 0): one Delaunay per persistent component (the separated path)
        cluster_stride: int = 8
        # The first carve on a short scene: the anchor waits for min(min_carve_frames, the scene's frames) cached
        # frames, as the cluster wait does, and a rebuild that clustered no field (a fallback, or before the anchor)
        # is redone right after the next carve, once per carve.
        carve_fix: bool = False
        # > 0: once, at the freeze, before the frozen phase's first step, the clusters whose march has fewer faces
        # than this (empty ones included) leave the shell, mesh only: their tets and pivots go, every gaussian stays.
        # The frozen shell is then a few big clusters, and nothing is removed after it. Dropping whole clusters adds
        # no piece elsewhere: each cluster has its own Delaunay. With `freeze_clusters` the clusters counted are the
        # kept ones, as the last rebuild before the freeze re-tetrahedralized them.
        cluster_min_faces: int = 0
        # No tet (so no term, clustered component or live face) joins a moving object to the static background:
        # separate, one Delaunay over the fg pivots and one over the bg's; drop, the one Delaunay without the tets
        # joining them (`tets.SPLITS`)
        split_fg_bg: Literal["off", "separate", "drop"] = "off"
        # Where tearing looks. reference: tearing (`eq:tearing`) measures each edge at the reference
        # configuration alone (the canonical pose; GOF's static large-edge test), not its max over the cached frames.
        tear_frames: Literal["all", "reference"] = "all"
        # Keep the clusters of the first shell update that tears (one label per pivot, carried by its gaussian, so a
        # densified gaussian's new pivots join their parent's cluster); later updates re-tetrahedralize each kept
        # cluster on the current pivots without tearing again.
        freeze_clusters: bool = False

    @classmethod
    def check(cls, cfg):
        if cfg.milo.n_pivots not in PIVOT_COUNTS:
            raise ValueError(f"{flag(cls, 'n_pivots')} must be one of {PIVOT_COUNTS}, "
                             f"got {cfg.milo.n_pivots}")
        if cfg.milo.cluster_tolerance <= 0:
            raise ValueError(f"{flag(cls, 'cluster_tolerance')} must be > 0: the mesh is one Delaunay per persistent "
                             f"component, cut at that tolerance (got {cfg.milo.cluster_tolerance})")
        if getattr(cfg.milo, "cluster_min_faces", 0) < 0:
            raise ValueError(f"{flag(cls, 'cluster_min_faces')} must be non-negative")

    def __init__(self, cfg):
        super().__init__(cfg)
        self.cameras, self.terms, self.live_path = None, [], None
        self.tets = self.components = self.stretch = self.live_step = None
        self.next_rebuild = self.next_reanchor = 0
        # The first anchor lands on the carve only for a field no checkpoint trained.
        self.field_untrained, self.due_since, self.pending = True, None, {}
        self.rebuild_on_carve = False  # --milo.carve-fix: the last rebuild clustered no field
        self.untrained_ckpt = False  # every checkpoint holds a field, anchored or not
        self.counts = {"cluster_fallback": 0, "live_write_failures": 0, "live_skipped_empty_cache": 0}
        self.model_ref, self.frozen_pending = None, None  # `--milo.freeze-clusters`: the labels' rows, on resume
        self.tear_logged = False
        self.frozen = False  # the trainer's `shell_frozen` at the last `rebuild`
        self.shell_pending = None  # the checkpoint's frozen shell, restored by `rebuild`
        self.freeze_step = None  # the trainer's first frozen step (`shell_freeze_step`), seen at the last pre_step
        self.cluster_filtered = False  # `--milo.cluster-min-faces`: the freeze's drop is done (checkpointed)

    def alloc(self, model):  # after `load_extra_state`: a re-allocated field anchors at once
        realloc = any([ensure_occupancy(gp, self.cfg.n_pivots)
                       for gp in model.parts()])  # a list: no short-circuit
        self.field_untrained = realloc or self.untrained_ckpt
        if realloc:
            self.next_reanchor, self.due_since = 0, None
        self.model_ref = model
        if self.cfg.freeze_clusters and self.frozen_pending is not None:  # a resume: the checkpoint's labels
            rows = {"fg": model.num_fg_gaussians, "bg": model.num_gaussians - model.num_fg_gaussians}
            got = {p: int(v.shape[0]) for p, v in self.frozen_pending.items()}
            if got != rows:
                raise ValueError(f"--milo.freeze-clusters: the checkpoint's labels have {got} rows, the model {rows}")
            self.set_frozen(model, torch.cat([self.frozen_pending["fg"], self.frozen_pending["bg"]]))
            guru.info(f"milo freeze-clusters: the clusters frozen at step {self.frozen_pending.get('step', '?')} "
                      "restored from the checkpoint")
        self.frozen_pending = None

    def extra_state(self):
        d = {"next_reanchor": self.next_reanchor, "due_since": self.due_since,
             "field_untrained": self.field_untrained, "next_rebuild": self.next_rebuild}
        if self.cfg.cluster_min_faces > 0:  # a resume past the freeze never drops again
            d["cluster_filtered"] = self.cluster_filtered
        # The frozen shell, and also the shell that will freeze: a checkpoint taken after the last rebuild before the
        # freeze (a run stopped just before the freeze step) resumes onto it instead of building a new one from the
        # resumed state.
        last = self.freeze_step is not None and self.next_rebuild >= self.freeze_step
        if (self.frozen or last) and self.tets is not None:
            st = self.stretch
            d["frozen_shell"] = {"tets": self.tets.detach().cpu(), "components": self.components,
                                 "stretch": None if st is None else replace(
                                     st, key=st.key.detach().cpu(), max_len=st.max_len.detach().cpu())}
        if self.cfg.freeze_clusters and self.model_ref is not None and self.frozen_labels(self.model_ref) is not None:
            d["frozen_clusters"] = {p.lower(): getattr(gp, FROZEN).detach().cpu().clone()
                                    for p, gp in zip(("fg", "bg"), self.model_ref.parts())}
        return d

    def load_extra_state(self, d):
        self.next_reanchor, self.due_since = d["next_reanchor"], d["due_since"]
        self.untrained_ckpt = d.get("field_untrained", False)
        self.next_rebuild = d.get("next_rebuild", 0)
        self.cluster_filtered = d.get("cluster_filtered", False)
        self.frozen_pending = d.get("frozen_clusters")
        self.shell_pending = d.get("frozen_shell")

    # -- `--milo.freeze-clusters`: one label per pivot, a row buffer of each part (so it follows densify and cull) --

    @staticmethod
    def frozen_labels(model) -> Tensor | None:
        """(G, K) long labels of the frozen clusters (-1: a dropped pivot), fg rows first; None before the freeze."""
        bufs = [getattr(gp, FROZEN, None) for gp in model.parts()]
        if any(b is None for b in bufs) or not bufs:
            return None
        return torch.cat(bufs)

    @staticmethod
    def set_frozen(model, labels: Tensor) -> None:
        n = model.num_fg_gaussians
        parts = list(model.parts())
        parts[0].add_row_buffer(FROZEN, labels[:n].clone(), persistent=False)
        if len(parts) > 1:
            parts[1].add_row_buffer(FROZEN, labels[n:].clone(), persistent=False)

    def freeze_now(self, model, comps: SurfaceComponents, device, step: int | None = None) -> None:
        """Keep `comps`' partition: each pivot's label on its gaussian's row (the topology-less bucket -1)."""
        lab = torch.as_tensor(comps.pivot_label, dtype=torch.long)
        if comps.topology_less is not None:
            lab = torch.where(lab == comps.topology_less, torch.full_like(lab, -1), lab)
        self.set_frozen(model, lab.reshape(model.num_gaussians, self.cfg.n_pivots).to(device))
        guru.info(f"milo freeze-clusters: keeping the {comps.num_components} clusters of this shell update"
                  + (f" (step {step})" if step is not None else "") + " for the rest of training")

    def frozen_components(self, labels: Tensor, tets: Tensor, model) -> SurfaceComponents:
        """The kept partition as `SurfaceComponents` over the current march of the per-cluster `tets` (nothing torn:
        every vertex and face kept), for the live mesh."""
        num_pivots = labels.numel()
        surf = marching_tetrahedra(tets, self.iso(model) - occupancy_all(model).reshape(-1), num_verts=num_pivots)
        edge = surf.edge.cpu().numpy()
        lab = labels.cpu().numpy()
        incident = np.zeros(num_pivots, dtype=bool)
        incident[edge.reshape(-1)] = True
        vert_label = lab[edge[:, 0]] if len(edge) else np.zeros(0, dtype=np.int64)
        return SurfaceComponents(pivot_label=lab, vert_label=vert_label,
                                 keep_vert=np.ones(len(edge), dtype=bool),
                                 keep_face=np.ones(surf.num_faces, dtype=bool), incident=incident,
                                 num_components=int(len(np.unique(lab[lab >= 0]))),
                                 topology_less=-1 if bool((lab < 0).any()) else None,
                                 tolerance=float(self.cfg.cluster_tolerance))

    def setup(self, tr):
        require_normals(tr.model, "milo")
        raster.require_available()
        self.cameras = next(x for x in tr.active if x.name == "shared.camera_cache")
        if not self.field_untrained and not len(self.cameras):
            raise ValueError("this checkpoint holds a trained occupancy field but no camera cache (a checkpoint "
                             "from before the cache was saved), which cannot be resumed: restart the run")
        self.terms = [x for x in tr.active if x.stage != "step"]
        self.live_path = os.path.join(tr.work_dir, "meshes", "live.npz")
        # A trainer may hold the mesh back (the D3DGS tracker, until its normal field has trained).
        self.start = getattr(tr, "mesh_start", 0)
        guru.info(f"milo from step {self.start}: {self.cfg.n_pivots} pivots, "
                  f"terms {[t.name for t in self.terms]}, occupancy "
                  + ("fresh" if self.field_untrained else "from the checkpoint"))

    def active(self, step: int) -> bool:
        return step >= getattr(self, "start", 0)

    def offsets(self, model) -> Tensor:
        """(G, K, 3) live pivot offsets."""
        scales = model.get_scales_all()
        unit = unit_normals_local(model.get_normals_local_all(), scales)
        return pivot_offsets_local(unit, scales, self.cfg.n_pivots, self.cfg.std_factor)[0]

    @torch.no_grad()
    def tet_stats(self, model, means: Tensor, quats: Tensor, n: int = 100_000) -> dict:
        """How `n` drawn tets stand against their Delaunay winding, whatever the mesh terms: the
        canonical ones (fg and bg), and the moving ones posed at the batch's frames."""
        tet = self.tets[torch.randint(self.tets.shape[0], (n,), device=self.tets.device)].long()
        gauss, slot = tet // self.cfg.n_pivots, tet % self.cfg.n_pivots
        off = self.offsets(model)[gauss, slot]
        cm, cq = pose_at(model, None)
        q = signed_quality(pose_offsets(cm[gauss], cq[gauss], off))
        out = {"canon_inverted": (q < 0).float().mean(), "canon_flat": (q.abs() < FLAT).float().mean(),
               "canon_quality": q.median()}
        mov = (gauss < model.num_fg_gaussians).any(dim=1)
        if bool(mov.any()):
            g, o = gauss[mov], off[mov]
            qt = signed_quality(pose_offsets(means[:, g], quats[:, g], o.expand(len(means), -1, -1, -1)))
            out.update(posed_inverted=(qt < 0).float().mean(), posed_quality=qt.median())
        return {k: float(v) for k, v in out.items()}

    def iso(self, model) -> float:
        """The occupancy level the surface is marched at: the render's tau."""
        return ours.knobs(model)["tau"]

    @torch.no_grad()
    def rebuild(self, model, step: int, frozen: bool = False) -> dict:
        """Re-anchor the occupancy, then re-tetrahedralize, each when due. The anchor goes
        first: a fresh 0.5 field marches empty, and clustering that drops every pivot. A `frozen`
        shell (the trainer's `shell_frozen`) only builds the tets it lacks (once, from the frozen state, after the
        freeze's control round), on its frozen occupancy; a resume puts the checkpoint's shell back."""
        c, stats, cams = self.cfg, {}, self.cameras
        self.frozen = bool(frozen)
        reanchor, due = step >= self.next_reanchor and len(cams), step >= self.next_rebuild
        if frozen:
            reanchor, due = False, False
        if self.tets is None and self.shell_pending is not None and not due:
            # A resume onto the checkpoint's shell: the frozen one, or the last one built before the freeze (a run
            # stopped between that rebuild and the freeze must not build a new one from the resumed state).
            stats.update(self.restore_shell(model, step))
        if frozen and self.tets is not None:
            stats.update(self.freeze_filter(model, step))
        if not (reanchor or due or self.tets is None):
            return stats
        pivots = build_pivots(model, c.n_pivots, c.std_factor)
        if reanchor:
            if self.due_since is None:
                self.due_since = step
            # A few cached frames carry no parallax; wait for more, but one period at most.
            need = max(c.min_carve_frames, 1)
            if c.carve_fix:  # a scene shorter than that carves once all its frames are cached
                need = min(need, model.num_frames)
            if len(cams) < need and step - self.due_since < max(c.reanchor_every, 1):
                stats["anchor_waiting"] = float(len(cams))
            else:
                if c.carve_fix and len(cams) < max(c.min_carve_frames, 1):
                    guru.info(f"milo carve-fix: anchoring at step {step} on all {len(cams)} cached frames "
                              f"(--milo.min-carve-frames {c.min_carve_frames})")
                views = cams.views()
                target = carve_occupancy(model, pivots, views, cams.img_wh).occupancy
                target = target.reshape(model.num_gaussians, c.n_pivots)
                current = occupancy_all(model)
                ema = 0.0 if self.field_untrained else float(c.reanchor_ema)
                new, n = ema * current + (1.0 - ema) * target, model.num_fg_gaussians
                stats.update(occ_drift=float((current - target).abs().mean()),
                             carve_frames=float(len(views)), anchor_ema=ema)
                set_occupancy(model.fg, new[:n])
                set_occupancy(model.bg, new[n:])
                self.next_reanchor = step + max(c.reanchor_every, 1)
                self.due_since, self.field_untrained = None, False
                if self.rebuild_on_carve:  # --milo.carve-fix: cluster this carve now, not at the next rebuild
                    due, self.rebuild_on_carve = True, False
                    stats["carve_fix_rebuild"] = 1.0
                    guru.info(f"milo carve-fix: rebuilding the tets on the carve at step {step}")
        if due or self.tets is None:  # a resume builds (a frozen shell: unless kept), the schedule stays
            self.shell_pending = None  # a new shell: the checkpoint's is stale from here
            points = pivots.points  # the canonical pivots
            # Wound positive on `points`, clustered or not (`tets.orient`): from here a negative
            # signed volume is a tet turned over since this Delaunay.
            if c.split_fg_bg != "off":  # the clustering below then cuts each part's surface alone
                self.tets = triangulate_split(points, pivots.gauss < pivots.num_fg, c.split_fg_bg).int()
            else:
                self.tets = triangulate(points).int()
            tets, info = self.cluster(model, pivots, self.tets, points)
            self.tets = tets.int()
            stats.update(info)
            # A field with no crossing (none carved yet) clusters nothing: redo it after the next carve, once
            self.rebuild_on_carve = c.carve_fix and (info.get("clusters") == 0.0 or "anchor_waiting" in stats)
            stats["delaunay_frame"] = -1.0  # marks a build (canonical Delaunay) in the step's stats
            if due:
                self.next_rebuild = step + max(c.rebuild_every, 1)
            if frozen:  # a frozen shell built now (none kept): the freeze's drop, if not done yet
                stats.update(self.freeze_filter(model, step))
            stats["tets"] = float(self.tets.shape[0])
        return stats

    @torch.no_grad()
    def drop_small_clusters(self, model, tets: Tensor, labels) -> tuple[Tensor, dict]:
        """`tets` (clustered: no tet spans two labels) without the clusters whose march at the current occupancy has
        fewer than `cluster_min_faces` faces, empty ones included; `labels` (P,) the pivots' cluster labels."""
        n, dev = int(self.cfg.cluster_min_faces), tets.device
        lab = torch.as_tensor(np.asarray(labels), dtype=torch.long, device=dev)
        tl = lab[tets[:, 0].long()]
        surf = marching_tetrahedra(tets, self.iso(model) - occupancy_all(model).reshape(-1).to(dev),
                                   num_verts=lab.numel())
        fl = lab[surf.edge[surf.faces[:, 0].long(), 0].long()] if surf.num_faces else tl.new_zeros(0)
        per = torch.bincount(fl, minlength=int(lab.max()) + 1) if lab.numel() else fl
        uniq = torch.unique(tl)
        small = uniq[per[uniq] < n]
        keep = ~torch.isin(tl, small)
        return tets[keep], {"cluster_filter_clusters": float(uniq.numel()),
                            "cluster_filter_dropped": float(small.numel()),
                            "cluster_filter_faces_dropped": float(per[small].sum()),
                            "cluster_filter_faces_kept": float(surf.num_faces) - float(per[small].sum()),
                            "cluster_filter_tets_dropped": float((~keep).sum())}

    @torch.no_grad()
    def freeze_filter(self, model, step: int) -> dict:
        """`--milo.cluster-min-faces`, once, at the freeze, before the frozen phase's
        first step: the small clusters leave the shell about to be frozen. Never again after it (checkpointed), so
        nothing is removed from the frozen shell."""
        if self.cfg.cluster_min_faces <= 0 or self.cluster_filtered:
            return {}
        self.cluster_filtered = True
        if self.components is None:  # the clustering fell back to the global Delaunay: no clusters to count
            guru.warning(f"cluster filter @ {step}: no clustered shell at the freeze; nothing dropped")
            return {"cluster_filter_skipped": 1.0}
        tets, st = self.drop_small_clusters(model, self.tets, self.components.pivot_label)
        self.tets = tets.int()  # the stretch table covers a superset of these edges: still valid
        guru.info(f"cluster filter @ {step} (freeze): {int(st['cluster_filter_dropped'])} of "
                  f"{int(st['cluster_filter_clusters'])} clusters under {self.cfg.cluster_min_faces} faces leave the "
                  f"shell ({int(st['cluster_filter_faces_dropped'])} faces, {int(st['cluster_filter_tets_dropped'])} "
                  "tets; every gaussian stays); the shell freezes with the rest")
        return {**st, "cluster_filter_at_freeze": 1.0}

    def restore_shell(self, model, step: int) -> dict:
        """The checkpoint's frozen shell (its tets, clusters and edge stretch) back in place of a new Delaunay
        (`rebuild`): a new one would strand the occupancy trained on the old one."""
        sh, self.shell_pending = self.shell_pending, None
        dev, n = occupancy_all(model).device, model.num_gaussians * self.cfg.n_pivots
        tets = sh["tets"].to(dev)
        if tets.numel() and int(tets.max()) >= n:
            raise ValueError(f"the checkpoint's frozen shell indexes pivot {int(tets.max())}, this model has {n}")
        st = sh["stretch"]
        self.tets, self.components = tets, sh["components"]
        self.stretch = None if st is None else replace(st, key=st.key.to(dev), max_len=st.max_len.to(dev))
        guru.info(f"milo frozen shell restored from the checkpoint at step {step}: {tets.shape[0]} tets, no new "
                  "Delaunay")
        return {"tets": float(tets.shape[0]), "shell_restored": 1.0}

    @torch.no_grad()
    def cluster(self, model, pivots, tets_global: Tensor, points: Tensor) -> tuple[Tensor, dict]:
        """One Delaunay per persistent component of the live march (the separated path)."""
        c = self.cfg
        # Each frame once: a rig caches several views per frame, all posed alike.
        frames = list(dict.fromkeys(t for t, _, _ in self.cameras.views(stride=max(c.cluster_stride, 1))))
        if c.tear_frames == "reference":  # the reference configuration alone (pivot_edge_max_length's base)
            if not self.tear_logged:
                guru.info("milo tear-frames reference: tearing measures each edge at the reference configuration "
                          f"only, not over the {len(frames)} cached frames")
                self.tear_logged = True
            frames = []
        if c.freeze_clusters and self.frozen_labels(model) is not None:
            return self.cluster_frozen(model, pivots, tets_global, points, frames)
        stretch = pivot_edge_max_length(model, pivots, tets_global, frames)
        surf = marching_tetrahedra(tets_global, self.iso(model) - occupancy_all(model).reshape(-1),
                                   num_verts=pivots.num_pivots)
        comps, labels, drop = components_of(surf, stretch, pivots, float(c.cluster_tolerance))
        info = {"tets_global": float(tets_global.shape[0])}
        try:
            tets, skipped = clustered_triangulate(points, labels, drop=drop)
        except ValueError as e:
            # No stale partition may outlive this, or the live.npz binding raises.
            self.components = self.stretch = None
            self.counts["cluster_fallback"] += 1
            guru.warning(f"mesh clustering produced no tetrahedra ({e}); supervising the uncut "
                         "global Delaunay until the next rebuild")
            return tets_global, {**info, "clusters": 0.0}
        self.components = comps
        # Re-measured: `EdgeStretch.of` refuses edges of another tetrahedralization. Held on the
        # CPU: only `write_live` reads it.
        st = pivot_edge_max_length(model, pivots, tets, frames) if self.live_path else None
        self.stretch = None if st is None else replace(st, key=st.key.cpu(), max_len=st.max_len.cpu())
        if c.freeze_clusters and comps.num_components > 0:  # the first shell update that tears
            self.freeze_now(model, comps, points.device)
            info["clusters_frozen_now"] = 1.0
        return tets, {**info, "clusters": float(comps.num_components),
                      "clusters_skipped": float(len(skipped))}

    @torch.no_grad()
    def cluster_frozen(self, model, pivots, tets_global: Tensor, points: Tensor, frames) -> tuple[Tensor, dict]:
        """`--milo.freeze-clusters` after the freeze: one Delaunay per kept cluster on the current pivots (each
        pivot labelled by its gaussian's row; -1 dropped), no tearing."""
        labels = self.frozen_labels(model).reshape(-1).to(points.device)
        info = {"tets_global": float(tets_global.shape[0]), "clusters_frozen": 1.0}
        try:
            tets, skipped = clustered_triangulate(points, labels, drop=(-1,))
        except ValueError as e:
            self.components = self.stretch = None
            self.counts["cluster_fallback"] += 1
            guru.warning(f"frozen clusters produced no tetrahedra ({e}); supervising the uncut global Delaunay "
                         "until the next rebuild")
            return tets_global, {**info, "clusters": 0.0}
        self.components = self.frozen_components(labels, tets, model)
        st = pivot_edge_max_length(model, pivots, tets, frames) if self.live_path else None
        self.stretch = None if st is None else replace(st, key=st.key.cpu(), max_len=st.max_len.cpu())
        return tets, {**info, "clusters": float(self.components.num_components),
                      "clusters_skipped": float(len(skipped))}

    @torch.no_grad()
    def save_live(self, model, step: int, rebuild: bool = True, frozen: bool = False) -> None:
        """Write `live.npz` right after the checkpoint, so both describe one population."""
        if not self.live_path:
            return
        if not len(self.cameras):  # the clustered rebuild needs views
            self.counts["live_skipped_empty_cache"] += 1
            guru.warning(f"no camera cached at step {step}; keeping the previous {self.live_path}")
            return
        # Held for the next `compute`; only the final save usually reaches a due rebuild here.
        if rebuild:
            self.pending.update(self.rebuild(model, step, frozen=frozen))
        if self.tets is not None:
            self.write_live(model, step)

    def write_live(self, model, step: int) -> None:
        tol = float(self.cfg.cluster_tolerance)
        fallback = self.components is None
        meta = {"source": "mesh_loop", "step": int(step), "occupancy": "learned",
                "n_pivots": int(self.cfg.n_pivots), "cluster_tolerance": tol, "cluster": True,
                "cluster_fallback": fallback, "separated": not fallback, "edge_scale_tolerance": tol}
        pivots = build_pivots(model, self.cfg.n_pivots, self.cfg.std_factor)
        try:
            sdf = self.iso(model) - occupancy_all(model).reshape(-1)
            build_binding(model, pivots, self.tets, sdf, stretch=self.stretch,
                          inherit=self.components, meta=meta)[0].save(self.live_path)
        except Exception as e:  # noqa: BLE001 - a preview never takes the run down
            self.counts["live_write_failures"] += 1
            guru.warning(f"could not write the live mesh to {self.live_path}: {e!r}")

    def after_save(self, ctx, path):
        # Mid-run: written in `pre_step` after step S's own rebuild, with batch S cached. A frozen shell
        # is written once at the end as trained (no row changes after the freeze); a completed resume without its
        # tets yet restores the kept shell there.
        frozen = trainer_member(ctx, "shell_frozen", False)
        if ctx.tr.epoch < freeze.run_epochs(ctx.tr.cfg):
            if not frozen:
                self.live_step = ctx.step
        else:
            self.save_live(ctx.model, ctx.step, rebuild=not frozen or self.tets is None, frozen=frozen)

    def invalidate(self) -> None:
        """Rebuild the tets and re-anchor on the next active step: control reorders pivots and
        makes the transmittance-derived occupancy stale everywhere."""
        self.next_rebuild = self.next_reanchor = 0
        self.tets = None

    def after_control(self, ctx, ran):
        if ran and self.frozen:
            # After the freeze no row is removed by any path, so the frozen shell is never
            # rebuilt; a row edit here is a bug upstream of milo, stopped before it re-tetrahedralizes the shell.
            raise RuntimeError(f"rows were edited at step {ctx.step}, after the shell froze: no prune after the "
                               "freeze, and the frozen shell is never rebuilt")
        if ran:
            self.invalidate()

    def pre_step(self, ctx):
        """`rebuild` before the forward, past every other pre_step (the camera cache, rendering.mip);
        a module never set up (no cameras) skips it."""
        m = ctx.model
        if self.cameras is None:
            return
        self.freeze_step = trainer_member(ctx, "shell_freeze_step", None)
        with m.keep_tracks():
            rebuilt = {}
            if self.active(ctx.step):
                rebuilt = self.rebuild(m, ctx.step, trainer_member(ctx, "shell_frozen", False))
                self.pending.update(rebuilt)
            if self.live_step == ctx.step:
                self.live_step = None
                self.save_live(m, ctx.step, rebuild=False)

    def compute(self, ctx, means, quats, w2cs, Ks, img_wh, gauss_depth, depth_masks, fg_masks,
                *, priors: PriorBatch) -> Tensor:
        """The weighted mesh loss of one step; `means`/`quats` (B, G, *) posed at the batch's
        cameras, `gauss_depth`/`depth_masks` (B, H, W, 1), `fg_masks` (B, H, W)."""
        c, model = self.cfg, ctx.model
        view = [t for t in self.terms
                if t.stage == "view" and (not getattr(t, "waits_for_control", False) or ctx.tr.control_over)]
        stats = {**self.pending}
        self.pending.clear()
        occ, iso = occupancy_all(model), self.iso(model)
        surf = marching_tetrahedra(self.tets, iso - occ.reshape(-1),
                                   num_verts=model.num_gaussians * c.n_pivots)
        stats.update(verts=float(surf.num_verts), faces=float(surf.num_faces),
                     occ_mean=float(occ.detach().mean()))
        stats.update(self.tet_stats(model, means, quats))
        off = self.offsets(model)
        pivots = StepPivots(model, means, quats, off)
        ctx.mesh = NS(tets=self.tets, occ=occ, iso=iso, means=means, quats=quats, pivots=pivots,
                      n_pivots=c.n_pivots, view=None, split_fg_bg=c.split_fg_bg, surf=surf)
        loss = means.new_zeros(())
        glob = [t for t in self.terms if t.stage == "global"]
        if glob and low_memory(ctx):  # posed once, outside the recomputed regions that share them
            pivots.canonical, pivots.posed
        for t in glob:
            loss = loss + ctx.recompute(partial(term_loss, t, ctx))
        if surf.num_faces == 0:  # before the first anchor: present, zero, attached
            loss = loss + occ.sum() * 0.0
        else:
            need_normal = any(getattr(t, "needs_normal", False) for t in view)
            per_view = {t: [] for t in view}
            for i in sample_views(c.num_views, means.shape[0], means.device).tolist():
                at = NS(i=i, w2c=w2cs[i], K=Ks[i], img_wh=img_wh, gauss_depth=gauss_depth[i],
                        depth_mask=depth_masks[i], fg_mask=fg_masks[i])
                for t, v in zip(view, ctx.recompute(partial(self.view_losses, ctx, view, at, need_normal, priors))):
                    per_view[t].append(v)
            for t in view:
                loss = loss + torch.stack(per_view[t]).mean()
        ctx.stats("mesh", {**stats, **self.counts})
        ctx.stat("ds/mesh/loss", loss.detach())
        return loss

    def view_losses(self, ctx, view, at, need_normal: bool, priors) -> list[Tensor]:
        """Each view term's loss at the batch view `at.i`, on the mesh posed and rasterized there."""
        model, m = ctx.model, ctx.mesh
        verts = m.surf.positions(m.pivots.at(at.i))
        out = (raster.render(verts, m.surf.faces, at.w2c, at.K, at.img_wh, antialias=True,
                             need_normal=need_normal, near=getattr(model, "mesh_near", raster.NEAR_EPS))
               if view else None)
        m.view = NS(i=at.i, verts=verts, faces=m.surf.faces, out=out, gauss_depth=at.gauss_depth,
                    depth_mask=at.depth_mask, fg_mask=at.fg_mask, w2c=at.w2c, K=at.K, img_wh=at.img_wh,
                    model=model, pb=priors, offset=m.pivots.offsets)
        return [t.loss(ctx)[0] for t in view]

    def loss(self, ctx):
        if not self.active(ctx.step):
            return None
        s, b, m = step_inputs(ctx), ctx.batch, ctx.model
        pb = PriorBatch(s.masks, b.get("depths"), s.depth_masks, b.get("normals"), s.ts, m.num_frames,
                        *(b.get(k) for k in TARGETS))
        return self.compute(ctx, s.means, s.quats, s.w2cs, s.Ks, s.img_wh, s.depth,
                            s.depth_masks, s.masks, priors=pb), {}
