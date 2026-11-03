# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The paper's LiDAR table: depth and normals against the iPhone LiDAR, which no method trains on, at every training
frame of an iPhone (DyCheck) scene.

    python -m scripts.evaluate lidar RUN [RUN ...] [--mesh live|NAME | --frames DIR | --gaussians | --prior] [--table OUT]

What is scored, per frame at the dataset's training camera (dataset world, the refined COLMAP world of the
preprocessed iPhone data):
- a mesh (`--mesh`, default live: the run's stored mesh posed at the frame; `--frames DIR`: any method's
  `DIR/meshes/frames/tNNNN.npz` in dataset world): depth and face normal at the first hit of each pixel centre's ray
  (Embree through trimesh), the normal rotated into the camera;
- `--gaussians` (Shape of Motion runs): the run's Gaussians through its own renderer at its own training camera: depth
  at the transmittance crossing and the rendered normals (and, as a diagnostic, `normal_from_depth`: the LiDAR's plane
  fit on the rendered depth);
- `--prior`: the input's monocular depth (Depth Anything aligned to COLMAP), its normals by the same plane fit.
Against the LiDAR `depth/1x/<frame>.npy` (metric z, 0 = none), on the pixels where the LiDAR is valid and the RGBA
alpha is set; `masked` adds the input's foreground masks, `full` is the whole image:
- depth: abs-rel |s z - z_L| / z_L after one scale per frame (s = median of z_L / z over the scored pixels), also with
  one scale per video (`absrel_seq`); delta = share of pixels with max(s z / z_L, z_L / (s z)) < 1.05;
- normals: the LiDAR normal of a pixel is the smallest-eigenvalue direction of the covariance of the back-projected
  LiDAR points in a (2r+1)^2 window (a least-squares plane fit; r = 6 at 960 x 720, about 3 samples of the 256 x 192
  sensor), oriented toward the camera, undefined where the window is not fully valid or spans a depth jump over 5 %
  of the centre depth (object edges); error = unsigned angle to the method's camera-space normal, mean over pixels per
  frame, then over frames.
Pixels a method does not cover are not scored (`coverage`). The table's cells (percent, degrees): foreground =
`masked.{absrel_frame, delta105, normal_mean_deg}` over the five iPhone scenes of the main table, full image = `full.*`
over the same scenes but paper-windmill, for which no baseline has a whole-scene run. Writes
RUN/eval/paper_lidar_<what>.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

FORMAT = "ds-paper-lidar/1"
R_WIN = 6  # plane-fit half window at 1x
DISC = 0.05  # a window spanning a relative depth jump over this has no LiDAR normal
NEAR = 1e-4  # mesh faces with a vertex nearer than this (camera z) are dropped
MIN_PX = 50  # a frame's set needs this many scored pixels
#: The table's full-image column leaves out these scenes (no baseline has a whole-scene run there).
FULL_EXCLUDE = ("paper-windmill",)


# ------------------------------------------------------------------------------------------------ the rules
def backproject(z, K):
    H, W = z.shape
    jj, ii = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    return np.stack([(jj - K[0, 2]) / K[0, 0] * z, (ii - K[1, 2]) / K[1, 1] * z, z], -1)


def plane_normals(z, K, valid, r=R_WIN, disc=DISC):
    """(H, W, 3) camera-space normals of the depth map `z` by a least-squares plane fit over (2r+1)^2 windows, toward
    the camera; NaN where undefined (module doc)."""
    from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter

    size = 2 * r + 1
    z = np.where(valid, z, 0.0).astype(np.float64)
    m = valid.astype(np.float64)
    cnt = uniform_filter(m, size, mode="constant")
    zmax = maximum_filter(np.where(valid, z, -np.inf), size, mode="constant", cval=-np.inf)
    zmin = minimum_filter(np.where(valid, z, np.inf), size, mode="constant", cval=np.inf)
    ok = (cnt > 1 - 1e-6) & valid & ((zmax - zmin) < disc * np.where(valid, z, np.inf))
    P = backproject(z, K)
    mu = np.stack([uniform_filter(P[..., k] * m, size, mode="constant") for k in range(3)], -1) / \
        np.maximum(cnt, 1e-9)[..., None]
    idx = np.nonzero(ok)
    C = np.empty((len(idx[0]), 3, 3))
    for a in range(3):
        for b in range(a, 3):
            e = uniform_filter(P[..., a] * P[..., b] * m, size, mode="constant") / np.maximum(cnt, 1e-9) - \
                mu[..., a] * mu[..., b]
            C[:, a, b] = C[:, b, a] = e[idx]
    N = np.full(z.shape + (3,), np.nan, np.float32)
    if len(idx[0]):
        _, v = np.linalg.eigh(C)
        n = v[:, :, 0]
        flip = (n * P[idx]).sum(-1) > 0
        n[flip] *= -1
        N[idx] = n
    return N


def unit(n):
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    out = n / np.maximum(length, 1e-12)
    out[(length[..., 0] < 1e-9) | ~np.isfinite(length[..., 0])] = np.nan
    return out


def frame_record(zm, nm, zl, nl, base, fg, extra_normals=None):
    """One frame: `zm` the method's depth (0 = none), `nm` its camera-space normals ((H, W, 3), NaN = none) or None,
    `zl` the LiDAR depth, `nl` the LiDAR normals, `base` LiDAR valid x RGBA alpha, `fg` the foreground mask. Per set:
    coverage, the ratios z_L / z, and each normal's angle mean / median / count."""
    out = {}
    for key, msk in (("masked", base & fg), ("full", base)):
        hit = msk & (zm > 0)
        rec = {"cov": (int(hit.sum()), int(msk.sum())),
               "r": (zl[hit] / zm[hit]).astype(np.float32) if hit.sum() >= MIN_PX else None}
        for name, n in (("normal", nm),) + tuple((extra_normals or {}).items()):
            if n is None:
                continue
            okn = hit & np.isfinite(nl[..., 0]) & np.isfinite(n[..., 0])
            if okn.sum() >= MIN_PX:
                c = np.clip(np.abs((n[okn] * nl[okn]).sum(-1)), 0, 1)
                ang = np.degrees(np.arccos(c))
                rec[name] = (float(ang.mean()), float(np.median(ang)), int(okn.sum()))
        out[key] = rec
    return out


def aggregate(frames):
    """The scene values from the frame records (module doc)."""
    out = {}
    for key in ("masked", "full"):
        rs = [(f["t"], f[key]["r"]) for f in frames if f[key]["r"] is not None]
        cov = [sum(f[key]["cov"][0] for f in frames), sum(f[key]["cov"][1] for f in frames)]
        if not rs:
            out[key] = None
            continue
        st = [float(np.median(r)) for _, r in rs]
        fe = [float(np.mean(np.abs(s / r - 1))) for s, (_, r) in zip(st, rs)]
        d105 = [float(np.mean(np.maximum(s / r, r / s) < 1.05)) for s, (_, r) in zip(st, rs)]
        s_seq = float(np.median(st))
        se = [float(np.mean(np.abs(s_seq / r - 1))) for _, r in rs]
        rec = {"absrel_frame": float(np.mean(fe)), "absrel_seq": float(np.mean(se)), "delta105": float(np.mean(d105)),
               "coverage": cov[0] / max(cov[1], 1), "frames": len(rs), "scale_spread": float(np.std(np.log(st)))}
        for name in sorted({k for f in frames for k in f[key] if k not in ("cov", "r")}):
            v = [f[key][name] for f in frames if name in f[key]]
            if v:
                rec[f"{name}_mean_deg"] = float(np.mean([x[0] for x in v]))
                rec[f"{name}_median_deg"] = float(np.mean([x[1] for x in v]))
                rec[f"{name}_frames"] = len(v)
        out[key] = rec
    return out


def mesh_depth(V, F, cam):
    """(H, W) camera z and (H, W, 3) camera-space face normals at the first hit of each pixel centre's ray (0 / NaN
    where none); faces with a vertex nearer than `NEAR` dropped."""
    import trimesh

    W, H = int(cam.wh[0]), int(cam.wh[1])
    w2c, K = cam.w2c_np, cam.K_np
    R, tr = w2c[:3, :3], w2c[:3, 3]
    zc = V @ R[2] + tr[2]
    Fk = F[(zc[F] > NEAR).all(1)]
    z = np.zeros((H, W), np.float32)
    n = np.full((H, W, 3), np.nan, np.float32)
    if len(Fk) == 0:
        return z, n
    jj, ii = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    d_cam = np.stack([(jj - K[0, 2]) / K[0, 0], (ii - K[1, 2]) / K[1, 1], np.ones_like(jj)], -1).reshape(-1, 3)
    o = -R.T @ tr
    dirs = d_cam @ R
    loc, ri, ti = trimesh.Trimesh(V, Fk, process=False).ray.intersects_location(np.repeat(o[None], len(dirs), 0),
                                                                              dirs, multiple_hits=False)
    zz = np.zeros(len(dirs), np.float32)
    zz[ri] = (loc @ R.T + tr)[:, 2]
    tri = V[Fk[ti]]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) @ R.T
    nn = np.full((len(dirs), 3), np.nan, np.float32)
    nn[ri] = unit(fn)
    return zz.reshape(H, W), nn.reshape(H, W, 3)


# ------------------------------------------------------------------------------------------------ sources
def lidar(S, cam):
    """The LiDAR depth of `cam`'s frame, its normals and the scoring base (LiDAR valid x the protocol's mask)."""
    zl = np.load(Path(S.root) / "depth" / "1x" / f"{cam.name}.npy").astype(np.float32).squeeze()
    nl = plane_normals(zl, cam.K_np, zl > 0)
    valid = S.valid(cam)
    base = (zl > 0) & (valid if valid is not None else True)
    return zl, nl, base


_JOB: dict = {}  # what the forked workers of `score_meshes` read


def _mesh_frame(k: int) -> dict:
    S, meshes = _JOB["S"], _JOB["meshes"]
    cam = S.views["train"][k]
    zl, nl, base = lidar(S, cam)
    V, F = meshes.frame(cam.t)
    z, n = mesh_depth(V, F, cam)
    if z.shape != zl.shape:
        raise ValueError(f"LiDAR {zl.shape} vs camera {z.shape}")
    return {**frame_record(z, n, zl, nl, base, S.fg(cam)), "t": cam.t}


def score_meshes(S, meshes, procs: int = 1) -> dict:
    """Every training frame of `S` against a mesh sequence (`meshes.frame(t)` -> (V, F) in dataset world, read on the
    CPU), frames scored by `procs` forked workers."""
    import multiprocessing as mp

    _JOB.update(S=S, meshes=meshes)
    try:
        ks = range(len(S.views["train"]))
        if procs <= 1:
            return aggregate([_mesh_frame(k) for k in ks])
        with mp.get_context("fork").Pool(procs) as pool:
            return aggregate(pool.map(_mesh_frame, ks, chunksize=1))
    finally:
        _JOB.clear()


class _Spilled:
    """A run's posed mesh written frame by frame to a temporary folder (posing needs the GPU, which forked workers
    may not touch), read back on the CPU."""

    def __init__(self, meshes, T: int, tmp: Path):
        self.dir, self.T = Path(tmp), T
        V, F = None, None
        for t in range(T):
            V, F = meshes.frame(t)
            np.save(self.dir / f"v{t:04d}.npy", V.astype(np.float32))
        np.save(self.dir / "faces.npy", F)

    def frame(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        return (np.load(self.dir / f"v{int(t):04d}.npy").astype(np.float64),
                np.load(self.dir / "faces.npy", mmap_mode="r").astype(np.int64))


def score_prior(S) -> dict:
    frames = []
    for cam in S.views["train"]:
        zl, nl, base = lidar(S, cam)
        z = S.depth_prior(cam).astype(np.float32)
        n = plane_normals(z, cam.K_np, z > 0)
        frames.append({**frame_record(z, n, zl, nl, base, S.fg(cam)), "t": cam.t})
    return aggregate(frames)


@torch.no_grad()
def score_gaussians(S, view) -> dict:
    """The run's Gaussians through its own renderer at its own training cameras (Shape of Motion runs: the model's
    `render` returns the transmittance-crossing depth and the rendered normals)."""
    if view.upstream != "som":
        raise ValueError("--gaussians scores Shape of Motion runs (the LiDAR exists on iPhone captures only)")
    cams = S.views["train"]
    run_cams = [c for f in view.cameras("train") for c in f]
    if len(cams) != view.num_frames or len(run_cams) != view.num_frames:
        raise ValueError(f"{len(cams)} dataset frames, {len(run_cams)} run cameras, {view.num_frames} in the run")
    frames = []
    for cam, rc in zip(cams, run_cams):
        zl, nl, base = lidar(S, cam)
        H, W = zl.shape
        out = view.model.render(cam.t, rc.w2c[None], rc.K[None], (W, H), return_depth=True)
        z = out["depth"][0, ..., 0].float().cpu().numpy()
        n = out.get("normal")
        n = unit(n[0].float().cpu().numpy()) if n is not None else None
        if n is not None:
            n[z <= 0] = np.nan
        nd = plane_normals(z, rc.K.cpu().numpy().astype(np.float64), z > 0)
        frames.append({**frame_record(z, n, zl, nl, base, S.fg(cam), extra_normals={"normal_from_depth": nd}),
                       "t": cam.t})
    res = aggregate(frames)
    res["K_check"] = {"dataset": np.asarray(cams[0].K_np).tolist(), "run": run_cams[0].K.cpu().numpy().tolist()}
    return res


def table_cells(scores: dict) -> dict:
    """The table's six cells of one scene (percent, degrees)."""
    def get(s, k, mul):
        v = (scores.get(s) or {}).get(k)
        return None if v is None else mul * float(v)
    return {f"{s}_{c}": get(s, k, m) for s in ("masked", "full")
            for c, k, m in (("absrel", "absrel_frame", 100.0), ("delta105", "delta105", 100.0),
                            ("normal", "normal_mean_deg", 1.0))}


def table(docs: list[dict]) -> dict:
    """The table row over scenes: foreground cells over every doc, full-image cells over those not in
    `FULL_EXCLUDE`; a column is None unless every scene has it."""
    row = {}
    for c in table_cells({}):
        use = [d for d in docs if not (c.startswith("full") and d["scene"] in FULL_EXCLUDE)]
        vals = [d["table"][c] for d in use if d["table"].get(c) is not None]
        row[c] = float(np.mean(vals)) if vals and len(vals) == len(use) else None
        row[f"{c}_scenes"] = [d["scene"] for d in use]
    return row


def evaluate(run: Path, what: str, mesh: str = "live", frames_dir: Path | None = None, wrapper=None,
             data_dir=None, procs: int = 8) -> dict:
    from dynamic_shells.eval import protocol
    from dynamic_shells.eval.separation import FrameFolder, RunMesh

    tic = time.perf_counter()
    view = protocol.open_run(run, wrapper, **({"data_dir": data_dir} if data_dir else {}))
    if view.dataset != "iphone":
        raise ValueError(f"{run}: the LiDAR exists on iPhone captures only, not {view.dataset}")
    root, _ = protocol.data_root(view)
    S = protocol.scene("iphone", view.scene, root)
    if what == "gaussians":
        scores, source = score_gaussians(S, view), "the run's Gaussians (own renderer, own training cameras)"
    elif what == "prior":
        scores, source = score_prior(S), "the input's depth prior (Depth Anything aligned to COLMAP)"
    elif frames_dir is not None:
        scores, source = score_meshes(S, FrameFolder(frames_dir, S.T), procs), f"frames of {frames_dir}"
    else:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="ds_lidar_") as tmp:
            scores = score_meshes(S, _Spilled(RunMesh(view, mesh), S.T, Path(tmp)), procs)
        source = f"meshes/{mesh}.npz posed at every frame"
    return {"format": FORMAT, "run": str(run), "dataset": view.dataset, "scene": str(view.scene), "what": what,
            "mesh": mesh if what == "mesh" and frames_dir is None else None, "source": source, **scores,
            "table": table_cells(scores),
            "rule": {"r_win": R_WIN, "disc": DISC, "near": NEAR, "min_px": MIN_PX, "delta": 1.05},
            "seconds": round(time.perf_counter() - tic, 1)}


def parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="lidar", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", type=Path, nargs="+", metavar="RUN")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--mesh", default="live", help="the run's mesh, meshes/<NAME>.npz (default live)")
    g.add_argument("--frames", type=Path, help="score DIR/meshes/frames/tNNNN.npz (dataset world) on RUN's scene")
    g.add_argument("--gaussians", action="store_true", help="the run's Gaussians instead of a mesh")
    g.add_argument("--prior", action="store_true", help="the input's depth prior instead of a mesh")
    p.add_argument("--data-dir", type=Path, help="the scene's data (default cfg.yaml's)")
    p.add_argument("--procs", type=int, default=8, help="CPU workers scoring a mesh's frames (default 8)")
    p.add_argument("--redo", action="store_true", help="recompute existing results")
    p.add_argument("--table", type=Path, help="also write the table row over the runs (their means) to this json")
    p.add_argument("--out", type=Path, help="one run: the json (default RUN/eval/paper_lidar_<what>.json)")
    return p.parse_args(argv)


def main(argv=None, wrapper=None) -> list[dict]:
    a = parse(argv)
    from dynamic_shells.post.view import write_json

    what = "gaussians" if a.gaussians else "prior" if a.prior else "mesh"
    tag = what if what != "mesh" else ("frames" if a.frames else a.mesh)
    docs = []
    for run in a.runs:
        out = a.out if (a.out and len(a.runs) == 1) else run / "eval" / f"paper_lidar_{tag}.json"
        if out.is_file() and not a.redo and not a.frames:
            doc = json.loads(out.read_text())
        else:
            doc = evaluate(run, what, a.mesh, a.frames, wrapper, a.data_dir, a.procs)
            write_json(out, doc)
        c = doc["table"]
        print(f"[lidar] {doc['scene']} {tag}: fg abs-rel {c['masked_absrel']}, delta {c['masked_delta105']}, normal "
              f"{c['masked_normal']}; full {c['full_absrel']}, {c['full_delta105']}, {c['full_normal']} "
              f"({doc['seconds']} s) -> {out}")
        docs.append(doc)
    if a.table:
        row = table(docs)
        write_json(a.table, {"format": FORMAT + "-table", "what": tag, "runs": [str(r) for r in a.runs], **row})
        print("[lidar] table: " + ", ".join(f"{k} {v:.1f}" for k, v in row.items()
                                           if not k.endswith("_scenes") and v is not None))
    return docs


if __name__ == "__main__":
    raise SystemExit("run it through the entry point: python -m scripts.evaluate lidar RUN ...")
