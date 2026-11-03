# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The `--mesh.*` modules: flags (`Cfg`), `requires` and hooks, run by `milo/loop.py`; the math of
`--mesh.<leaf>.*` is in `<leaf>.py` (the tet suite's, `canonical`, `posed` and `motion`, in `jacobian.py`)."""

from dataclasses import dataclass
from typing import Literal

import torch
from loguru import logger as guru
from torch import Tensor

from dynamic_shells.losses.mesh import depth_normal, jacobian, laplacian, prior_depth, prior_normal, temporal_arap
from dynamic_shells.milo.occupancy import occupancy_all
from dynamic_shells.milo.pivots import pivot_positions
from dynamic_shells.milo.tets import FLAT, signed_quality
from dynamic_shells.shared.normal_target import normal_target, prior_domain, refuse_lotus, refuse_lotus_dir
from dynamic_shells.plugin.ctx import low_memory
from dynamic_shells.plugin.module import Module, register


def moving(ctx, tets: Tensor) -> Tensor:
    """The rows of `tets` with a foreground corner: the background does not deform."""
    return tets[(tets // ctx.mesh.n_pivots < int(ctx.model.num_fg_gaussians)).any(dim=1)]


def inversion_tets(ctx, tets: Tensor) -> Tensor:
    """The foreground tets crossed by the current occupancy surface."""
    tets = moving(ctx, tets)
    if not tets.shape[0]:
        return tets
    with torch.no_grad():
        sdf = float(ctx.mesh.iso) - occupancy_all(ctx.model).reshape(-1)
        outside = (sdf[tets] > 0).sum(dim=1)
    return tets[(outside > 0) & (outside < 4)]


def canonical(ctx, tets: Tensor) -> Tensor:
    """(M, 4, 3) live canonical corners of `tets`."""
    return ctx.mesh.pivots.canonical[tets]


def posed(ctx, tets: Tensor) -> Tensor:
    """(B, M, 4, 3) corners of `tets` posed at the batch's frames."""
    return ctx.mesh.pivots.posed[:, tets]


#: With `--core.trainer.low-memory` a tet term runs over chunks of about this many (tet, frame) entries, each its
#: own recompute region (`Ctx.recompute`), so its backward holds one chunk at a time: the same sum, in another order.
CHUNK = 2_000_000


def chunks(ctx, n: int, per: int = 1) -> list[tuple[int, int]]:
    """Row ranges over `n` tets of `per` entries each (one per batch frame): all of them at once, or, with
    `--core.trainer.low-memory`, `CHUNK` entries at a time."""
    if not low_memory(ctx) or n == 0:
        return [(0, n)]
    step = max(1, CHUNK // max(int(per), 1))
    return [(a, min(n, a + step)) for a in range(0, n, step)]


def chunked(ctx, ranges, fn):
    """`fn(a, b)` summed over `ranges`, each range a recompute region; `fn` returns a tensor or a tuple of them.
    The step's pivots are posed first, outside the regions: a region must not leave state another reads."""
    ctx.mesh.pivots.canonical, ctx.mesh.pivots.posed  # noqa: B018  (cached properties)
    out = None
    for a, b in ranges:
        r = ctx.recompute(lambda a=a, b=b: fn(a, b))
        r = r if isinstance(r, tuple) else (r,)
        out = r if out is None else tuple(x + y for x, y in zip(out, r))
    return out


@register
class Jacobian(Module):
    """tet inversion

    Global mesh term: reads `ctx.model` and `ctx.mesh.{tets, pivots}`.
    `jacobian.inversion` on each tet's Jacobian from its live canonical pivots to the batch's posed
    ones, every foreground tet crossed by the current occupancy level but the flat
    ones; the tet suite (`mesh.canonical`, `mesh.posed`, `mesh.motion`) is the alternative.
    """

    name, order, stage = "mesh.jacobian", 11, "global"
    switches = ("w_inversion", "eps")
    requires = ("milo",)

    @dataclass
    class Cfg:
        w_inversion: float = 0.0
        eps: float = 0.5  # the det J inversion holds tets above

    def loss(self, ctx):
        c, m = self.cfg, ctx.mesh
        tets = inversion_tets(ctx, m.tets)
        rest = canonical(ctx, tets)
        with torch.no_grad():
            sound = signed_quality(rest).abs() >= FLAT
        if not bool(sound.any()):
            return m.means.new_zeros(()), {}
        tets, rest = tets[sound], rest[sound]
        det = jacobian.det3(jacobian.jacobians(rest, posed(ctx, tets)))  # (B, M)
        term = jacobian.inversion(det, c.eps).mean()
        with torch.no_grad():
            ctx.stats(self.name, {"inversion_loss": term.detach(), "inverted": (det < 0).float().mean(),
                                  "det": det.median(), "tets": det.shape[1], "flat": 1.0 - sound.float().mean()})
        return c.w_inversion * term, {}


@register
class Canonical(Module):
    """canonical tet shape

    Global mesh term: reads `ctx.model` and `ctx.mesh.{tets, pivots}`. `jacobian.shape`
    on the tets' live canonical corners: nicely shaped, and the right way out since the Delaunay. `scope` all: every
    tet, fg and bg alike; fg: the tets with a foreground corner (`moving`, as `mesh.posed`), the sum still divided by
    the count of every tet, so a foreground tet keeps the weight it has under all and the background gets none.
    """

    name, order, stage = "mesh.canonical", 12, "global"
    requires = ("milo",)

    @dataclass
    class Cfg:
        w_shape: float = 0.0
        scope: Literal["all", "fg"] = "all"

    def loss(self, ctx):
        c = self.cfg
        tets = ctx.mesh.tets
        if c.scope == "fg":
            n_all, tets = tets.shape[0], moving(ctx, tets)
            if tets.shape[0] == 0:
                return ctx.mesh.means.new_zeros(()), {}
            parts = chunks(ctx, tets.shape[0])
            if len(parts) == 1:
                term = jacobian.shape(canonical(ctx, tets)).sum() / n_all
            else:
                term = chunked(ctx, parts, lambda a, b: jacobian.shape(canonical(ctx, tets[a:b])).sum())[0] / n_all
            ctx.stat(f"ds/{self.name}/shape_loss", term.detach())
            return c.w_shape * term, {}
        parts = chunks(ctx, tets.shape[0])
        if len(parts) == 1:
            term = jacobian.shape(canonical(ctx, tets)).mean()
        else:
            term = chunked(ctx, parts, lambda a, b: jacobian.shape(canonical(ctx, tets[a:b])).sum())[0] / tets.shape[0]
        ctx.stat(f"ds/{self.name}/shape_loss", term.detach())
        return c.w_shape * term, {}


@register
class Posed(Module):
    """posed tet shape

    Global mesh term: reads `ctx.model` and `ctx.mesh.{tets, pivots}`.
    `jacobian.shape` on every tet posed at every batch frame: nicely shaped, and the right way
    out against its Delaunay winding whatever the canonical does. Bg-only tets are left to
    `mesh.canonical`: they do not move.
    """

    name, order, stage = "mesh.posed", 13, "global"
    requires = ("milo",)

    @dataclass
    class Cfg:
        w_shape: float = 0.0

    def loss(self, ctx):
        c, m = self.cfg, ctx.mesh
        tet = moving(ctx, m.tets)
        if tet.shape[0] == 0:
            return m.means.new_zeros(()), {}
        B = len(m.means)
        parts = chunks(ctx, tet.shape[0], B)
        if len(parts) == 1:
            term = jacobian.shape(posed(ctx, tet)).mean()
        else:
            term = chunked(ctx, parts, lambda a, b: jacobian.shape(posed(ctx, tet[a:b])).sum())[0] / (B * tet.shape[0])
        ctx.stat(f"ds/{self.name}/shape_loss", term.detach())
        return c.w_shape * term, {}


@register
class Motion(Module):
    """motion volume

    Global mesh term: reads `ctx.model` and `ctx.mesh.{tets, pivots}`.
    `jacobian.volume` on every tet's motion from its live canonical corners to the batch's posed ones,
    where `det J > 0`. Tets whose canonical is flat or turned over (`jacobian.valid_rest`) are left to
    `mesh.canonical`, posed tets turned over to `mesh.posed`, bg-only ones to neither (J = I).
    """

    name, order, stage = "mesh.motion", 14, "global"
    requires = ("milo",)

    @dataclass
    class Cfg:
        w_volume: float = 0.0

    @classmethod
    def enabled(cls, c) -> bool:
        return c.w_volume > 0

    def loss(self, ctx):
        c, m = self.cfg, ctx.mesh
        tets = moving(ctx, m.tets)
        if len(chunks(ctx, tets.shape[0], len(m.means))) > 1:
            return self.chunked_loss(ctx, tets)
        rest = canonical(ctx, tets)
        ok = jacobian.valid_rest(rest)
        if not bool(ok.any()):
            return m.means.new_zeros(()), {}
        tets, rest = tets[ok], rest[ok]
        J = jacobian.jacobians(rest, posed(ctx, tets))               # (B, M, 3, 3)
        pos = jacobian.det3(J).detach() > 0
        if not bool(pos.any()):
            return m.means.new_zeros(()), {}
        # The others stand in as identities so no inverted motion reaches the energy, or its backward.
        J = torch.where(pos[..., None, None], J, torch.eye(3, device=J.device, dtype=J.dtype))
        term = jacobian.volume(J)[pos].mean()
        ctx.stats(self.name, {"valid": ok.float().mean(), "positive": pos.float().mean(),
                              "volume_loss": term.detach()})
        return m.means.new_zeros(()) + c.w_volume * term, {}

    def chunked_loss(self, ctx, tets):
        """`loss` in chunks (`chunks`): the energy's sum over the positive (tet, frame) pairs, over their count."""
        c, m = self.cfg, ctx.mesh
        with torch.no_grad():
            ok = jacobian.valid_rest(canonical(ctx, tets))
        if not bool(ok.any()):
            return m.means.new_zeros(()), {}
        n_moving, tets = tets.shape[0], tets[ok]

        def part(a, b):
            J = jacobian.jacobians(canonical(ctx, tets[a:b]), posed(ctx, tets[a:b]))
            pos = jacobian.det3(J).detach() > 0
            J = torch.where(pos[..., None, None], J, torch.eye(3, device=J.device, dtype=J.dtype))
            return pos.sum(), jacobian.volume(J)[pos].sum()

        n_pos, total = chunked(ctx, chunks(ctx, tets.shape[0], len(m.means)), part)
        if not bool(n_pos > 0):
            return m.means.new_zeros(()), {}
        term = total / n_pos
        ctx.stats(self.name, {"valid": ok.sum() / n_moving, "positive": n_pos / (len(m.means) * tets.shape[0]),
                              "volume_loss": term.detach()})
        return m.means.new_zeros(()) + c.w_volume * term, {}


@register
class DepthNormal(Module):
    """mesh-in-loop depth / mesh-in-loop normal

    View mesh term: reads `ctx.mesh.view.{out, gauss_depth, depth_mask, fg_mask, K}` and
    returns its weighted term for that view. On if either weight is; milo runs it once density
    control is over (`waits_for_control`: each control round rebuilds the tets), and rasterizes the
    normal only if `w_normal > 0`.
    """

    name, order, stage = "mesh.depth_normal", 20, "view"
    switches = ("w_depth", "w_normal")
    requires = ("milo",)
    needs_normal = property(lambda s: s.cfg.w_normal > 0)
    waits_for_control = True

    @dataclass
    class Cfg:
        w_depth: float = 0.0
        w_normal: float = 0.0

    @classmethod
    def enabled(cls, c) -> bool:
        return c.w_depth > 0 or c.w_normal > 0

    def loss(self, ctx):
        c, v = self.cfg, ctx.mesh.view
        d, n, stats = depth_normal.depth_normal_terms(v.out, v.gauss_depth, v.depth_mask, v.fg_mask, v.K,
                                         normal=c.w_normal > 0)
        on = [(k, w, t) for k, w, t in (("depth", c.w_depth, d), ("normal", c.w_normal, n))
              if w > 0]
        stats.update({f"mesh_{k}_loss": t.detach() for k, _, t in on})
        ctx.stats(self.name, stats, "mesh_")
        return sum(w * t for _, w, t in on), {}


@register
class Laplacian(Module):
    """mesh Laplacian

    A shrinking term with no data side: pair it with --mesh.depth-normal.w-depth, or it only
    shrinks the surface. View mesh term: reads the posed `ctx.mesh.view.{verts, faces}` of each view
    milo draws, and needs no camera of its own.
    """

    name, order, stage = "mesh.laplacian", 10, "view"
    requires = ("milo",)

    @dataclass
    class Cfg:
        w: float = 0.0

    def loss(self, ctx):
        m, v = ctx.mesh, ctx.mesh.view
        if getattr(m, "laplacian_adjacency", None) is None:  # one surface per step: every view shares it
            m.laplacian_adjacency = laplacian.adjacency(v.faces, v.verts.shape[0], v.verts.dtype)
        return self.weighted(ctx, laplacian.laplacian_smoothing(v.verts, v.faces, m.laplacian_adjacency))


@register
class TemporalArap(Module):
    """mesh ARAP between frames

    View mesh term: the posed `ctx.mesh.view.verts` (frame t) against the same marched surface
    (`ctx.mesh.surf`: same faces, same vertex rule) posed at t - 1 and t + 1 and held fixed, ARAP over the mesh
    edges (`temporal_arap.py`): zero for any locally rigid motion, large for a face that folds or turns over
    between frames. Only the edges with a foreground end (a pivot on a fg gaussian).
    """

    name, order, stage = "mesh.temporal_arap", 15, "view"
    requires = ("milo",)
    upstreams = ("som", "d3dgs.refine")  # needs frame t + 1, which the D3DGS tracker has not reached

    @dataclass
    class Cfg:
        w: float = 0.0
        slide: bool = True  # the term may also slide vertices along their tet edges (through the occupancy); off:
        # only the gaussians' poses and pivot offsets receive its gradient

    def setup(self, tr):
        if tr.model.num_frames < 2:
            raise ValueError("--mesh.temporal-arap.w relates neighbouring frames, and this sequence has one")
        guru.info(f"mesh.temporal_arap ACTIVE w={self.cfg.w} slide={self.cfg.slide}")

    def loss(self, ctx):
        c, m, v = self.cfg, ctx.mesh, ctx.mesh.view
        model, surf = v.model, m.surf
        t = int(v.pb.ts[v.i])
        if getattr(m, "arap_edges", None) is None:  # one surface per step: every view shares its edges
            keep = (torch.div(surf.edge, m.n_pivots, rounding_mode="floor") < model.num_fg_gaussians).any(1)
            edges = temporal_arap.face_edges(v.faces, keep)
            m.arap_edges = (edges, temporal_arap.edge_vertices(edges))
        edges, on_edges = m.arap_edges
        near = temporal_arap.neighbour_frames(t, model.num_frames)
        with torch.no_grad():
            nm, nq = model.compute_poses_all(torch.tensor(near, device=v.verts.device))
        verts = v.verts
        if not c.slide:
            p = m.pivots.at(v.i)
            w = surf.weight.detach()[:, None]
            verts = p[surf.edge[:, 0]] * (1.0 - w) + p[surf.edge[:, 1]] * w
        total = v.verts.new_zeros(())
        for j in range(len(near)):
            with torch.no_grad():
                ref = surf.positions(pivot_positions(nm[:, j], nq[:, j], v.offset.detach()))
            e, stats = temporal_arap.arap_energy(verts, ref, edges, on_edges)
            total = total + e / len(near)
            ctx.stats(self.name, stats)
        return self.weighted(ctx, total)


@register
class PriorDepth(Module):
    """mesh depth vs the mono depth prior

    A view term of milo. Reads the view record `ctx.mesh.view` (`out`, the loop's
    whole-mesh render, `pb` and `i`) and rasterizes nothing.
    """

    name, order, stage = "mesh.prior_depth", 31, "view"
    upstreams = ("som",)  # a monocular depth prior
    requires = ("milo",)

    @dataclass
    class Cfg:
        w: float = 0.0
        quantile: float = 0.98

    def loss(self, ctx):
        v, c = ctx.mesh.view, self.cfg
        # `depth_masks` is (B, H, W, 1): a trailing 1 would broadcast the domain to (H, H, W).
        loss, stats = prior_depth.depth_prior_loss(v.out["depth"][..., 0], v.out["coverage"],
                                       v.pb.depths[v.i], valid_mask=v.pb.depth_masks[v.i][..., 0],
                                       quantile=c.quantile)
        ctx.stats(self.name, stats, "mesh_prior_")
        return c.w * loss, {}


@register
class PriorNormal(Module):
    """mesh face normal vs an external normal prior (Lotus, else mono depth)

    A view term of milo. Reads the view record `ctx.mesh.view` (`out`, the loop's
    whole-mesh render, `K`, `pb` and `i`) and rasterizes nothing.
    """

    name, order, stage = "mesh.prior_normal", 32, "view"
    upstreams = ("som",)  # a monocular depth or normal prior
    requires = ("milo",)
    needs_normal = True  # milo rasterizes `normal` only if an active term sets this

    @dataclass
    class Cfg:
        w: float = 0.0

    @classmethod
    def check(cls, cfg):
        refuse_lotus_dir(cfg, cls.name)  # before data loads; `loss` checks the batch too

    def loss(self, ctx):
        v = ctx.mesh.view
        refuse_lotus(v.pb.normals, self.name)
        target, source = normal_target(v.pb.depths[v.i], v.K,
                                       lotus=None if v.pb.normals is None else v.pb.normals[v.i])
        # No `rendered_depth=`: that is the gaussian map's validity, not the mesh's.
        valid = prior_domain(v.pb.depths[v.i], target, mask=v.pb.depth_masks[v.i])
        loss, stats = prior_normal.mesh_normal_prior_loss(v.out["normal"], v.out["coverage"], target, valid)
        ctx.stats(self.name, stats, "np_mesh_")
        ctx.stat(f"ds/{self.name}/target_is_lotus", source == "lotus")
        return self.cfg.w * loss, {}
