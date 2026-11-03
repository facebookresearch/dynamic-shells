# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Mesh extraction into RUN/meshes/<name>.npz, against the run's view, for both upstreams.

- `live`: the training loop's own mesh (`meshes/live.npz`), as saved at this checkpoint's step on this population; on
  SoM otherwise re-extracted with the recipe in cfg.yaml (D3DGS: as saved only).
- `tqslim`: the post-processing, two steps on `live`'s foreground, the background unchanged:
  - Taubin smoothing (`milo/taubin.py`, Taubin 1995): the same (lam, mu) umbrella-Laplacian filter of the fixed
    connectivity applied to every frame's posed vertices (`--taubin-iterations`, default 10), so the faces,
    correspondence and clusters are live's;
  - sequence QSlim (`post/qslim.py`): edge collapses chosen on quadric errors summed over every frame, one
    connectivity for the whole sequence, no collapse that flips or degenerates a face in any frame, each vertex at its
    own optimum in each frame, down to `--qslim-fraction` (0.41) of the foreground faces (or `--qslim-target` faces).
  Stored per frame (`frame_verts`) with the foreground faces (`fg_faces`).
- `qslim`: the post-processing without the smoothing; `taubin`: without the simplification (`post_name`).

Every mesh records its cost (`seconds_total`, `peak_gpu_mem_mb`) in its meta.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
from loguru import logger as guru
from torch import Tensor

from dynamic_shells.milo.extract import export_ply
from dynamic_shells.post.view import NotApplicable

#: The post-processing's meshes: name -> (Taubin smoothing, sequence QSlim).
POST = {"tqslim": (True, True), "qslim": (False, True), "taubin": (True, False)}
#: The share of a mesh's foreground faces sequence QSlim keeps (50k of Panoptic juggle's 122k).
QSLIM_FRACTION = 0.41


def post_name(taubin: bool = True, qslim: bool = True) -> str:
    """The mesh the post-processing makes with these steps: `tqslim` (both), `qslim` (no Taubin smoothing), `taubin`
    (no QSlim)."""
    for name, steps in POST.items():
        if steps == (taubin, qslim):
            return name
    raise ValueError("the post-processing needs Taubin smoothing or QSlim (the unprocessed mesh is live)")


def _cost(binding, tic: float):
    meta = dict(binding.meta or {})
    meta["seconds_total"] = round(time.perf_counter() - tic, 1)
    if torch.cuda.is_available():
        meta["peak_gpu_mem_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
    binding.meta = meta
    return binding


@torch.no_grad()
def extract(view, name: str, *, ply_frames=(0,), taubin_iterations: int | None = None,
            qslim_fraction: float | None = None, qslim_target: int | None = None):
    """Extract mesh `name` (live, or one of `POST`) and save RUN/meshes/<name>.npz (+ <name>_tNNN.ply per
    `ply_frames`)."""
    if name != "live" and name not in POST:
        raise ValueError(f"mesh {name!r}: live or {', '.join(POST)}")
    out = view.path / "meshes" / f"{name}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    tic = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    if name == "live":
        binding = _live(view, out)
    else:
        taubin, qslim = POST[name]
        if qslim:
            binding = _qslim(view, "taubin" if taubin else "live", qslim_fraction, qslim_target, taubin_iterations)
        else:
            binding = _taubin(view, "live", taubin_iterations)
        binding = _cost(binding, tic)
        binding.save(str(out))
    guru.info(f"{name}: {binding.num_verts} verts / {binding.num_faces} faces -> {out}")
    for t in ply_frames:
        if 0 <= t < view.num_frames and binding.num_faces:
            export_ply(str(out.with_name(f"{name}_t{t:03d}.ply")),
                       binding.verts_at(view.model, t, view.device), binding.faces, binding.vert_colors)
    return binding


def _live(view, out: Path):
    try:
        binding = view.mesh("live")
    except (OSError, ValueError) as e:
        if view.upstream != "som":
            raise NotApplicable(f"no usable meshes/live.npz ({e}), and a D3DGS run cannot re-extract it") from e
        guru.info(f"no usable meshes/live.npz ({e}); re-extracting with the recipe in cfg.yaml")
        binding = _recipe(view)
        binding.save(str(out))
        return binding
    guru.info(f"the training loop's own mesh at step {view.step}")
    return binding


def _taubin(view, source: str, iterations: int | None):
    from dynamic_shells.milo.binding import MeshBinding
    from dynamic_shells.milo.taubin import TaubinSmoothing, TaubinSpec, moving_part, smooth_frames

    try:
        mesh = view.mesh(source)
    except (OSError, ValueError) as e:
        raise NotApplicable(f"Taubin smoothing reads meshes/{source}.npz, and this run has no usable one: {e}") from e
    spec = TaubinSpec() if iterations is None else TaubinSpec(iterations=iterations)
    device = mesh.faces.device
    graph, moving = moving_part(mesh.pivot_gauss, mesh.edge, mesh.faces, mesh.num_fg, spec.part)
    smoother = TaubinSmoothing(graph, mesh.num_verts, spec, moving)
    frames = smooth_frames(lambda t: mesh.verts_at(view.model, t, device), view.num_frames, smoother, device)
    meta = {**(mesh.meta or {}), "method": "taubin", "from": source, "step": view.step, "work_dir": view.path.name,
            "bg_pose": getattr(view, "bg_pose", None), "taubin": spec.as_dict(),
            "taubin_moving_verts": int(smoother.move.sum()), "taubin_graph_faces": int(graph.shape[0])}
    meta.pop("seconds_total", None)
    meta.pop("peak_gpu_mem_mb", None)
    out = MeshBinding(edge=mesh.edge, weight=mesh.weight, faces=mesh.faces, pivot_gauss=mesh.pivot_gauss,
                      pivot_offset=mesh.pivot_offset, num_fg=mesh.num_fg, num_gauss=mesh.num_gauss,
                      vert_colors=mesh.vert_colors, vert_cluster=mesh.vert_cluster, vert_stretch=mesh.vert_stretch,
                      meta=meta, frame_verts=frames)
    guru.info(f"{source} Taubin-smoothed ({spec.iterations} x lam {spec.lam} / mu {spec.mu}, {spec.part}): "
              f"{meta['taubin_moving_verts']} of {mesh.num_verts} verts move, {view.num_frames} frames")
    return out


def _taubin_source(view, iterations: int | None = None):
    """QSlim's input `taubin`: RUN/meshes/taubin.npz when it is live smoothed with this operator (default: 10
    iterations), else the same smoothing computed here and not saved (an existing taubin.npz is never rewritten).
    -> (mesh, where)."""
    from dynamic_shells.milo.taubin import TaubinSpec

    spec = TaubinSpec() if iterations is None else TaubinSpec(iterations=iterations)
    try:
        mesh = view.mesh("taubin")
        meta = mesh.meta or {}
        if meta.get("from") == "live" and meta.get("taubin") == spec.as_dict():
            return mesh, "meshes/taubin.npz"
        guru.info("meshes/taubin.npz is not live under this Taubin operator: smoothing live here instead")
    except (OSError, ValueError):
        pass
    return _taubin(view, "live", iterations), "computed from live (not saved)"


def _posed_frames(mesh, view, device) -> Tensor:
    """(T, V, 3) float32 on the CPU: the mesh at every frame (stored, or its rule posed)."""
    out = None
    for t in range(view.num_frames):
        v = mesh.verts_at(view.model, t, device).float().cpu()
        if out is None:
            out = torch.empty(view.num_frames, *v.shape, dtype=torch.float32)
        out[t] = v
    return out


def _qslim(view, source: str, fraction: float | None, target: int | None, taubin_iterations: int | None = None):
    """Sequence QSlim of `source`'s foreground (the faces whose three vertices are foreground, Taubin's `moving_part`).
    Connected pieces that share a vertex with a background face, or that QSlim's input checks refuse (it needs an
    oriented 2-manifold), stay as they are, with the background; the rest go through one call, whose collapses are
    ordered over all of them."""
    import warnings

    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from dynamic_shells.milo.binding import MeshBinding
    from dynamic_shells.post import qslim

    if source == "taubin":
        mesh, taubin_from = _taubin_source(view, taubin_iterations)
    else:
        taubin_from = None
        try:
            mesh = view.mesh(source)
        except (OSError, ValueError) as e:
            raise NotApplicable(f"QSlim reads meshes/{source}.npz, and this run has no usable one: {e}") from e
    fraction = QSLIM_FRACTION if fraction is None else float(fraction)
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"--qslim-fraction {fraction}: in (0, 1]")
    device = mesh.faces.device
    frames = _posed_frames(mesh, view, device)  # (T, V, 3)
    faces = mesh.faces.cpu().numpy().astype(np.int64)
    V = frames.shape[1]
    fg_v = (mesh.pivot_gauss[mesh.edge] < mesh.num_fg).all(1).cpu().numpy()
    fg_f = fg_v[faces].all(1)
    on_bg = np.zeros(V, dtype=bool)
    on_bg[faces[~fg_f].reshape(-1)] = True
    # Pieces of the foreground: connected components of its faces through shared vertices.
    ff = faces[fg_f]
    nf = len(ff)
    comp = np.full(nf, -1, dtype=np.int64)
    if nf:
        rows = np.repeat(np.arange(nf), 3)
        g = coo_matrix((np.ones(3 * nf), (rows, ff.reshape(-1))), shape=(nf, V)).tocsr()
        _, lab = connected_components(g @ g.T, directed=False)
        comp = lab
    pieces = int(comp.max() + 1) if nf else 0
    touching = np.zeros(pieces, dtype=bool)
    if nf:
        np.logical_or.at(touching, comp, on_bg[ff].any(1))
    bad: dict[int, str] = {}

    def checks(sel):
        f = ff[sel]
        used, local = np.unique(f, return_inverse=True)
        return local.reshape(-1, 3), frames[:, used].numpy(), used

    def validate(c) -> str | None:
        f, v, _ = checks(comp == c)
        try:
            qslim._validate_arrays(f, v, 0, "mean")
            qslim._Simplifier(f.astype(np.int64), v, "mean")
        except (qslim.MeshValidationError, FloatingPointError) as e:
            return str(e)
        return None

    eligible = ~touching
    sel = eligible[comp] if nf else np.zeros(0, dtype=bool)
    stats, caught, out = {}, [], None
    while sel.any():
        f, v, used = checks(sel)
        goal = int(target) if target is not None else int(round(fraction * len(f)))
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                out = qslim.qslim_sequence(f, v, goal, reduce="mean")
            caught = [f"{x.category.__name__}: {x.message}" for x in w]
            stats = dict(qslim.LAST_STATS)
            break
        except qslim.MeshValidationError:
            for c in np.flatnonzero(eligible):  # find the refused pieces, keep them, retry the rest
                if (why := validate(c)) is not None:
                    bad[int(c)] = why
                    eligible[c] = False
            sel = eligible[comp]
            if not bad:
                raise
    simplified = sel if out is not None else np.zeros(nf, dtype=bool)
    # The new mesh: every vertex not used only by simplified faces (bg, kept pieces), then QSlim's vertices.
    only_new = np.zeros(V, dtype=bool)
    if out is not None:
        only_new[ff[simplified].reshape(-1)] = True
        only_new[faces[~np.isin(np.arange(len(faces)), np.flatnonzero(fg_f)[simplified])].reshape(-1)] = False
    keep_v = np.flatnonzero(~only_new)
    remap = np.full(V, -1, dtype=np.int64)
    remap[keep_v] = np.arange(len(keep_v))
    simplified_faces = np.flatnonzero(fg_f)[simplified]
    kept_faces = np.setdiff1d(np.arange(len(faces)), simplified_faces)
    new_faces = [remap[faces[kept_faces]]]
    new_fg = [fg_f[kept_faces]]
    src = keep_v
    new_frames = [frames[:, keep_v]]
    if out is not None:
        qf, qv, qsrc = out
        orig = used[qsrc]  # QSlim's vertex -> the surviving original vertex (provenance only)
        new_faces.append(qf.astype(np.int64) + len(keep_v))
        new_fg.append(np.ones(len(qf), dtype=bool))
        src = np.concatenate([keep_v, orig])
        new_frames.append(torch.from_numpy(np.ascontiguousarray(qv, dtype=np.float32)))
    faces_n = torch.from_numpy(np.concatenate(new_faces)).to(device)
    srct = torch.from_numpy(src).to(device)
    pick = lambda x: None if x is None else x[srct.to(x.device)]  # noqa: E731
    label = None
    if mesh.vert_cluster is not None:  # a face's label is its first corner's (live's convention); QSlim's faces lie
        corner = pick(mesh.vert_cluster)[faces_n]  # inside one piece, whose vertices share one label: checked
        n_new = len(out[0]) if out is not None else 0
        if n_new and not bool((corner[-n_new:] == corner[-n_new:, :1]).all()):
            raise AssertionError("qslim: a simplified face's corners carry different cluster labels")
        label = corner[:, 0].cpu()
    meta = {**(mesh.meta or {}), "method": "qslim", "from": source, "taubin_from": taubin_from, "step": view.step,
            "work_dir": view.path.name,
            "bg_pose": getattr(view, "bg_pose", None), "qslim_fraction": fraction, "qslim_target": target,
            "qslim_reduce": "mean", "qslim_fg_faces_in": int(nf), "qslim_fg_pieces": pieces,
            "qslim_simplified_faces_in": int(simplified.sum()), "qslim_faces_out": int(len(out[0])) if out else 0,
            "qslim_kept_pieces_touching_bg": int(touching.sum()), "qslim_kept_pieces_refused": bad,
            "qslim_stats": {k: v for k, v in stats.items() if isinstance(v, (bool, int, float, str))},
            "qslim_warnings": caught[:20], "qslim_impl_sha256": "fff464d91f7b980622b54cb600b0f8d6951d9b5600118751783714d873a5b715",
            "provenance": "edge/weight/pivot_* name each vertex's surviving source vertex; never re-pose from them"}
    meta.pop("seconds_total", None)
    meta.pop("peak_gpu_mem_mb", None)
    binding = MeshBinding(edge=pick(mesh.edge), weight=pick(mesh.weight), faces=faces_n, pivot_gauss=mesh.pivot_gauss,
                          pivot_offset=mesh.pivot_offset, num_fg=mesh.num_fg, num_gauss=mesh.num_gauss,
                          vert_colors=pick(mesh.vert_colors), vert_cluster=pick(mesh.vert_cluster),
                          vert_stretch=pick(mesh.vert_stretch), meta=meta,
                          frame_verts=torch.cat(new_frames, dim=1), fg_faces=torch.from_numpy(np.concatenate(new_fg)),
                          face_label=label)
    if stats and not stats.get("target_met", True):
        guru.warning(f"qslim: target not met ({stats.get('output_faces')} faces > {stats.get('target_faces')})")
    guru.info(f"{source} QSlim: foreground {nf} -> {int(fg_f[kept_faces].sum()) + meta['qslim_faces_out']} faces "
              f"({pieces} pieces: {int(touching.sum())} touch the background, {len(bad)} refused, kept as they are), "
              f"background unchanged, {view.num_frames} frames")
    return binding


def _recipe(view):
    from dynamic_shells.milo.extract import extract as build
    from dynamic_shells.milo.spec import MeshSpec, run_info

    info = run_info(view.cfg, view.model)
    if not info["trained"]:
        raise NotApplicable("this run never trained with the mesh losses, so there is no recipe to reproduce")
    cams = [c for f in view.cameras("train") for c in f]
    binding, _ = build(view.model, [(c.t, c.w2c, c.K) for c in cams], cams[0].wh, MeshSpec.from_cfg(view.cfg)).build(
        extra_meta={"step": view.step, "work_dir": view.path.name})
    return binding
