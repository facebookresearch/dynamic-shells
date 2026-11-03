# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The textured mesh: one flat colour per triangle of RUN/meshes/<name>.npz fitted to the train
views (`dynamic_shells/milo/texture.py`), for both upstreams through the run's view. Scores are
`evaluate --mesh`'s (`post/metrics.py`); this writes RUN/textures/<name>/: faces_rgb.npy, fit.json, <name>.mp4
(GT | shaded | textured) and an unwelded <name>_tNNN.ply per export frame.

A mesh that records its foreground faces (the `qslim` post-processing) also gets a UV texture of them (`milo/uvtex.py`:
one atlas for the whole sequence, 256 x 256, fitted on every training view; the background keeps its per-face colours):
uv.npz (uv, faces_uv, uv_faces), texture.png (OBJ convention) and <name>_uv_tNNN.obj/.mtl per export frame."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from loguru import logger as guru

from dynamic_shells.milo import raster, texture
from dynamic_shells.milo.extract import export_ply
from dynamic_shells.post.view import NotApplicable, write_json


def texture_views(view, split: str, frames=None, cams=None) -> list[texture.TextureView]:
    """`split`'s views of `frames` (`cams`: those camera ids only) as the fit and the video read them."""
    out = []
    for frame in view.cameras(split, frames):
        for cam in frame:
            if cams is not None and cam.cam not in cams:
                continue
            s = view.shot(cam)
            fg = s.fg if s.fg is not None else s.img.new_zeros(s.img.shape[:2])
            out.append(texture.TextureView(cam.t, cam.w2c, cam.K, s.img, s.valid, fg))
    return out


@torch.no_grad()
def write_video(posed, faces, views, colors, img_wh, path: Path, fps: float) -> None:
    """GT | flat-shaded geometry | textured: the shading tells a blurry texture from a broken mesh."""
    import imageio.v2 as imageio

    rows = []
    for t, w2c, K, img, _, _ in views:
        out = raster.render(posed(t), faces, w2c, K, img_wh, antialias=False, need_normal=True, face_attrs=colors,
                            near=posed.near)
        shade = (out["normal"][..., 2].abs().clamp(0, 1) * out["coverage"])[..., None].expand(-1, -1, 3)
        row = (torch.cat([img, shade, out["face_attrs"].clamp(0, 1)], dim=1).cpu().numpy() * 255).round()
        rows.append(row.astype(np.uint8))
    tmp = path.with_name(f".{path.name}.tmp.mp4")
    imageio.mimwrite(tmp, rows, fps=fps, quality=8, macro_block_size=8)
    tmp.replace(path)


def fit_uv(view, binding, colors, out_dir: Path, name: str, *, size: int, export_frames=(0,),
           seed: int = texture.DEFAULT_SEED, also=(), **fit_kw) -> dict:
    """The UV texture of `binding`'s foreground faces (`fg_faces`) into `out_dir`, from its per-face `colors`;
    `also`: more sizes fitted on the same atlas (texture_<S>.png, to compare)."""
    from dynamic_shells.milo import uvtex
    from dynamic_shells.post.metrics import eval_near

    if binding.frame_verts is None or getattr(binding, "fg_faces", None) is None:
        return {"note": "the mesh records no foreground faces with per-frame vertices: no UV texture"}
    dev = binding.faces.device
    uv_faces = torch.nonzero(binding.fg_faces.to(dev)).flatten()
    if not uv_faces.numel():
        return {"note": "no foreground faces: no UV texture"}
    used, local = torch.unique(binding.faces[uv_faces], return_inverse=True)
    faces_fg = local.reshape(-1, 3)
    fv = binding.frame_verts[:, used.to(binding.frame_verts.device)].cpu()  # (T, Vf, 3)
    tic = time.perf_counter()
    uv, fuv, info = uvtex.unwrap(faces_fg.cpu().numpy(), fv.numpy())
    t_unwrap = time.perf_counter() - tic
    uv_t, fuv_t = torch.as_tensor(uv, device=dev), torch.as_tensor(fuv, device=dev).long()
    init, covered = uvtex.bake(uv_t, fuv_t, colors[uv_faces].float(), size)
    near, _ = eval_near(view)
    views = []
    for frame in view.cameras("train"):  # every frame, every camera: the atlas is fitted on all the data
        for cam in frame:
            s = view.shot(cam)
            mask = s.valid > 0.5
            if s.fg is not None:
                mask = mask & (s.fg > 0.5)
            views.append((cam.t, cam.w2c, cam.K, (s.img.clamp(0, 1) * 255 + 0.5).byte(), mask))
    fvd = fv.to(dev)
    tex, stats = uvtex.fit(lambda t: fvd[t], faces_fg, uv_t, fuv_t, views, init, near=near, seed=seed, **fit_kw)
    extra, extra_stats = {}, {}
    for s in (int(s) for s in also if int(s) != size):  # the same atlas, another texture size
        init_s, _ = uvtex.bake(uv_t, fuv_t, colors[uv_faces].float(), s)
        extra[s], st = uvtex.fit(lambda t: fvd[t], faces_fg, uv_t, fuv_t, views, init_s, near=near, seed=seed, **fit_kw)
        extra_stats[str(s)] = {k: st[k] for k in ("size", "filter", "steps", "epochs", "seconds")} | {
            "final_l1": st["history"][-1]["l1"]}
    del views
    meta = {"size": size, "filter": stats["filter"], "unwrap": info, "unwrap_seconds": round(t_unwrap, 1),
            "chart_coverage": covered, "fit": stats, "faces": int(uv_faces.numel()), "also": extra_stats}
    uvtex.UVTexture(uv_t, fuv_t, uv_faces, tex, meta=meta).save(out_dir, also=extra)
    for t in (t for t in export_frames if 0 <= t < view.num_frames):
        uvtex.write_obj(out_dir / f"{name}_uv_t{t:03d}.obj", fv[t].numpy(), faces_fg.cpu().numpy(), uv, fuv,
                        "texture.png")
    guru.info(f"UV texture {size}: {int(uv_faces.numel())} faces, atlas pose {info['chosen_pose']} (L2 stretch "
              f"{info['chosen']['l2_stretch_mean']:.3f}), {stats['views']} views, {stats['seconds']} s")
    return {"size": size, "filter": stats["filter"], "steps": stats["steps"], "faces": int(uv_faces.numel()),
            "chosen_pose": info["chosen_pose"],
            "l2_stretch_mean": info["chosen"]["l2_stretch_mean"], "charts": info["chosen"]["charts"],
            "chart_coverage": covered, "views": stats["views"], "final_l1": stats["history"][-1]["l1"],
            "seconds": {"unwrap": round(t_unwrap, 1), "fit": stats["seconds"]}, "also": extra_stats}


def fit(view, mesh: str, *, name: str = "", iters: int = texture.DEFAULT_ITERS, lr: float = texture.DEFAULT_LR,
        lambda_dssim: float = texture.DEFAULT_LAMBDA_DSSIM, seed: int = texture.DEFAULT_SEED,
        skip_refine: bool = False, video: bool = True, video_fps: float = 15, export_frames=(0,),
        frame_stride: int | None = None, uv: int | None = None, uv_fit: dict | None = None) -> dict:
    """Fit RUN/meshes/<mesh>.npz's face colours into RUN/textures/<name or mesh>/. `frame_stride`: the fit's
    train frames (default every frame on SoM, every 5th on D3DGS, whose 27 cameras each frame make it 135x).
    `uv`: the UV texture's size (default `uvtex.SIZE` for a mesh recording its foreground faces, else none; 0: none)."""
    torch.manual_seed(seed)
    name = name or mesh
    out_path = Path(texture.texture_path(str(view.path), name))
    out_dir = out_path.parent
    if not (view.path / "meshes" / f"{mesh}.npz").is_file():
        raise NotApplicable(f"no meshes/{mesh}.npz")
    stride = frame_stride if frame_stride is not None else (5 if view.upstream == "d3dgs" else 1)
    doc = {"mesh": mesh, "step": view.step, "frame_stride": stride, "bg_pose": getattr(view, "bg_pose", None)}
    try:
        binding = view.mesh(mesh)
        note = None if binding.num_faces else "empty mesh (0 faces)"
    except (OSError, ValueError) as e:
        binding, note = None, str(e)
    if note:
        guru.warning(f"{note}; no texture")
        write_json(out_dir / "fit.json", doc | {"faces": 0, "iters": 0, "note": note})
        return doc
    raster.require_available()
    device = binding.faces.device
    train = texture_views(view, "train", range(0, view.num_frames, stride))
    H, W = train[0].img.shape[:2]
    faces = binding.faces
    posed = texture.PosedMesh(view.model, binding, device)
    guru.info(f"{mesh}: {binding.num_verts} verts, {binding.num_faces} faces, {len(train)} train views, {W}x{H}")
    res = texture.fit_face_colors(view.model, binding, train, (W, H), posed=posed, iters=iters, lr=lr,
                                  lambda_dssim=lambda_dssim, seed=seed, skip_refine=skip_refine, device=device)
    texture.save_face_colors(str(out_path), res.colors)
    doc |= {"faces": int(faces.shape[0]), "verts": int(binding.num_verts), "faces_seen": res.faces_seen,
            "iters": res.iters, "loss": res.loss, "views": len(train),
            "seconds": {k: round(v, 1) for k, v in res.seconds.items()}}
    write_json(out_dir / "fit.json", doc)
    if uv is None:
        from dynamic_shells.milo.uvtex import SIZE as UV_SIZE

        uv = UV_SIZE if getattr(binding, "fg_faces", None) is not None else 0
    if uv:
        doc["uv"] = fit_uv(view, binding, res.colors, out_dir, name, size=uv, export_frames=export_frames, seed=seed,
                           **(uv_fit or {}))
        write_json(out_dir / "fit.json", doc)
    colors = (res.colors[:, None].expand(-1, 3, -1).reshape(-1, 3) * 255).to(torch.uint8)
    for t in (t for t in export_frames if 0 <= t < view.num_frames):  # private corners keep faces flat in a PLY
        verts = posed(t)[faces].reshape(-1, 3)
        export_ply(str(out_dir / f"{name}_t{t:03d}.ply"), verts,
                   torch.arange(len(verts), device=device).reshape(-1, 3), colors)
    if video:
        clip = (texture_views(view, "eval", cams={"0"}) if view.upstream == "d3dgs" else train)
        write_video(posed, faces, clip, res.colors, (W, H), out_dir / f"{name}.mp4", video_fps)
    guru.info(f"wrote {out_dir}")
    return doc
