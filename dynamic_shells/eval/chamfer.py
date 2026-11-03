# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Chamfer distance to the ground-truth object surfaces on Kubric MOVi-F: accuracy, completeness and their mean, per
frame, averaged over the frames. CPU only.

    python -m scripts.evaluate chamfer RUN [RUN ...] --gso DIR [--fetch] [--table OUT]
    python -m scripts.evaluate chamfer DIR [DIR ...] --scenes ROOT --gso DIR      # any method's meshes

Ground truth: every object of the scene, its Google Scanned Objects mesh as Kubric renders it (`<gso>/<asset>/
visual_geometry.obj`, scaled by the instance's `scale` over the asset's largest `bounds` extent, rotated by its wxyz
quaternion, moved to its position, at every frame, from the converted scene's `scene.npz`). Floor and dome are not
ground truth. `--fetch` downloads missing assets from Kubric's public bucket.

Per frame t, in the Kubric world (metres; reported in cm), objects only, as the table's depth and normal errors
(foreground pixels):
- prediction: `N_PRED` points sampled uniformly by area on the faces whose centroid lies in the box of the
  ground-truth objects at t grown by `MARGIN`. A point is on the objects when its nearest ground-truth surface is an
  object rather than the floor (Kubric's dome: the plane z = 0 within the box); the other points are background
  (a method may or may not reconstruct it) and are not scored;
- ground truth: `N_GT` points sampled uniformly by area over all objects once (fixed seed), carried rigidly to t.
  A point is observed when, in some frame, it faces the input camera, lands on its own object in the ground-truth
  segmentation and agrees with the ground-truth depth within `DEPTH_TOL` (relative);
- accuracy = mean distance from the prediction's object points to the ground-truth objects; completeness = mean
  distance from the observed ground-truth points to the prediction's object points (`completeness_all`: from every
  ground-truth point); chamfer = (accuracy + completeness) / 2.
A frame with no prediction point on the objects is reported as missing; the scene means use the remaining frames.

A positional argument is a run (cfg.yaml: its live mesh, `--mesh` another) or a folder of per-frame meshes
(`DIR/meshes/frames/tNNNN.npz`, `verts` in dataset world and `faces`, one file per frame) on the scene named by its
`run.json` (`scene`) under `--scenes ROOT` (`ROOT/<scene>/scene.npz`). Writes DIR/eval/paper_chamfer_<mesh>.json.
"""

from __future__ import annotations

import argparse
import json
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np

FORMAT = "ds-paper-chamfer/1"
MARGIN = 0.5  # the prediction is scored inside the ground-truth objects' box grown by this (metres)
N_GT = 200_000  # ground-truth points per scene
N_PRED = 200_000  # prediction points per frame
DEPTH_TOL = 0.02  # observed: |z - z_gt| <= DEPTH_TOL x z_gt
SEED = 42
GSO_URL = "https://storage.googleapis.com/kubric-public/assets/GSO/{}.tar.gz"
# as the converted scenes store them (scripts/data/_kubric_source.py): pixel (i, j) lies at raster (j + 0.25, i + 0.25)
PIXEL_OFFSET = 0.25


# ------------------------------------------------------------------------------------------------ ground truth
def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """(..., 4) wxyz -> (..., 3, 3), as scripts/data/_kubric_source.py converts Kubric's quaternions."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def fetch_asset(gso: Path, asset: str) -> None:
    """Kubric's GSO asset `asset` into gso/<asset>/ (visual_geometry.obj, data.json)."""
    from urllib.parse import quote

    out = Path(gso) / asset
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "asset.tar.gz"
    urllib.request.urlretrieve(GSO_URL.format(quote(asset)), tmp)
    with tarfile.open(tmp) as tar:
        for name in ("visual_geometry.obj", "data.json"):
            tar.extract(name, out)
    tmp.unlink()


def load_asset(gso: Path, asset: str, fetch: bool = False) -> tuple[np.ndarray, np.ndarray, float]:
    """(V, F, largest extent of Kubric's `bounds`) of one GSO asset, in its own frame."""
    import trimesh

    d = Path(gso) / asset
    if not (d / "visual_geometry.obj").is_file():
        if not fetch:
            raise FileNotFoundError(f"{d}/visual_geometry.obj: missing (pass --fetch to download it)")
        fetch_asset(gso, asset)
    m = trimesh.load(d / "visual_geometry.obj", process=False, force="mesh", skip_materials=True)
    lo, hi = np.asarray(json.loads((d / "data.json").read_text())["kwargs"]["bounds"], np.float64)
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64), float(np.max(hi - lo))


def sample(V: np.ndarray, F: np.ndarray, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """`n` points uniform by area on (V, F) and their face normals."""
    e1, e2 = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
    cr = np.cross(e1, e2)
    area = np.linalg.norm(cr, axis=1)
    f = rng.choice(len(F), size=n, p=area / area.sum())
    u = rng.random((n, 2))
    flip = u.sum(1) > 1
    u[flip] = 1 - u[flip]
    pts = V[F[f, 0]] + u[:, :1] * e1[f] + u[:, 1:] * e2[f]
    return pts, cr[f] / np.maximum(area[f], 1e-30)[:, None]


class GroundTruth:
    """The scene's object surfaces: points in object frames, carried to any frame; which are observed."""

    def __init__(self, scene_dir: Path, gso: Path, fetch: bool = False):
        s = np.load(Path(scene_dir) / "scene.npz")
        c = np.load(Path(scene_dir) / "cams.npz")
        self.assets = [str(a) for a in s["inst_asset_id"]]
        self.R = quat_to_rot(s["inst_quaternions"].astype(np.float64))  # (N, T, 3, 3)
        self.P = s["inst_positions"].astype(np.float64)  # (N, T, 3)
        self.T = self.P.shape[1]
        meshes = []
        for i, a in enumerate(self.assets):
            V, F, ext = load_asset(gso, a, fetch)
            meshes.append((V * float(s["inst_scale"][i]) / ext, F))
        area = np.array([0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()
                         for V, F in meshes])
        counts = np.random.default_rng(SEED).multinomial(N_GT, area / area.sum())
        rng = np.random.default_rng(SEED + 1)
        pts, nrm, obj = [], [], []
        for i, ((V, F), n) in enumerate(zip(meshes, counts)):
            p, q = sample(V, F, int(n), rng)
            pts.append(p), nrm.append(q), obj.append(np.full(int(n), i))
        self.local, self.normal, self.obj = np.concatenate(pts), np.concatenate(nrm), np.concatenate(obj)
        self.area = float(area.sum())
        # observed in some frame: facing the camera, on its own object in the segmentation, at the GT depth
        seg, z_gt = s["seg"], np.load(Path(scene_dir) / "depth_z.npy")
        K, w2c = c["K"], c["w2c"]
        H, W = seg.shape[1:3]
        self.observed = np.zeros(len(self.local), bool)
        for t in range(self.T):
            X, Nn = self.at(t), self.normal_at(t)
            cam = np.linalg.inv(w2c[t])[:3, 3]
            Xc = X @ w2c[t][:3, :3].T + w2c[t][:3, 3]
            z = Xc[:, 2]
            ok = z > 1e-6
            uv = Xc @ K.T
            j = np.round(uv[:, 0] / np.where(ok, uv[:, 2], 1) - PIXEL_OFFSET).astype(np.int64)
            i = np.round(uv[:, 1] / np.where(ok, uv[:, 2], 1) - PIXEL_OFFSET).astype(np.int64)
            ok &= (j >= 0) & (j < W) & (i >= 0) & (i < H) & (np.einsum("nk,nk->n", Nn, cam - X) > 0)
            ii, jj = i[ok], j[ok]
            zg = z_gt[t][ii, jj]
            hit = (seg[t][ii, jj] == self.obj[ok] + 1) & (np.abs(z[ok] - zg) <= DEPTH_TOL * zg)
            self.observed[np.flatnonzero(ok)[hit]] = True

    def at(self, t: int) -> np.ndarray:
        """(N_GT, 3) ground-truth points at frame t, world."""
        R, P = self.R[self.obj, t], self.P[self.obj, t]
        return np.einsum("nij,nj->ni", R, self.local) + P

    def normal_at(self, t: int) -> np.ndarray:
        return np.einsum("nij,nj->ni", self.R[self.obj, t], self.normal)


# ------------------------------------------------------------------------------------------------ prediction
def crop(V: np.ndarray, F: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Faces of (V, F) with their centroid in the box [lo, hi]."""
    if len(F) == 0:
        return F
    c = V[F].mean(1)
    return F[(c >= lo).all(1) & (c <= hi).all(1)]


def score(meshes, gt: GroundTruth) -> dict:
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(SEED + 2)
    frames = []
    for t in range(gt.T):
        G = gt.at(t)
        lo, hi = G.min(0) - MARGIN, G.max(0) + MARGIN
        V, F = meshes.frame(t)
        Fc = crop(V, F, lo, hi)
        rec = {"t": t, "faces": int(len(F)), "faces_in_box": int(len(Fc))}
        if len(Fc) == 0 or not np.isfinite(V).all():
            frames.append({**rec, "missing": True})
            continue
        Pp, _ = sample(V, Fc, N_PRED, rng)
        d_acc = cKDTree(G).query(Pp, workers=-1)[0]
        on = d_acc < np.abs(Pp[:, 2])  # nearer an object than the floor
        rec["object_share"] = float(on.mean())
        if not on.any():
            frames.append({**rec, "missing": True})
            continue
        d_acc = d_acc[on]
        d_cmp = cKDTree(Pp[on]).query(G, workers=-1)[0]
        acc, cmp_obs, cmp_all = 100 * d_acc.mean(), 100 * d_cmp[gt.observed].mean(), 100 * d_cmp.mean()
        frames.append({**rec, "accuracy": acc, "completeness": cmp_obs, "completeness_all": cmp_all,
                       "chamfer": 0.5 * (acc + cmp_obs), "chamfer_all": 0.5 * (acc + cmp_all)})
    ok = [f for f in frames if not f.get("missing")]
    keys = ("chamfer", "accuracy", "completeness", "chamfer_all", "completeness_all")
    return {"frames_scored": len(ok), "frames_missing": len(frames) - len(ok),
            **{k: float(np.mean([f[k] for f in ok])) if ok else None for k in keys}, "per_frame": frames}


# ------------------------------------------------------------------------------------------------ entry point
def evaluate(src: Path, mesh: str, gso: Path, scenes: Path | None, fetch: bool, wrapper=None) -> dict:
    from dynamic_shells.eval.separation import FrameFolder, RunMesh

    tic = time.perf_counter()
    if (Path(src) / "cfg.yaml").is_file():
        from dynamic_shells.eval import protocol

        view = protocol.open_run(src, wrapper)
        if protocol.protocol_dataset(view.dataset) != "movif":
            raise ValueError(f"{src}: chamfer scores Kubric MOVi-F scenes, not {view.dataset}")
        scene_dir, name = protocol.data_root(view)[0], str(view.scene)
        gt = GroundTruth(scene_dir, gso, fetch)
        meshes, source = RunMesh(view, mesh), f"meshes/{mesh}.npz posed at every frame"
    else:
        if scenes is None:
            raise ValueError(f"{src}: a mesh folder needs --scenes ROOT")
        name = str(json.loads((Path(src) / "run.json").read_text())["scene"])
        scene_dir = Path(scenes) / name
        gt = GroundTruth(scene_dir, gso, fetch)
        meshes, source, mesh = FrameFolder(src, gt.T), f"frames of {src}", "frames"
    if meshes.T != gt.T:
        raise ValueError(f"{src}: {meshes.T} mesh frames, the scene has {gt.T}")
    scores = score(meshes, gt)
    return {"format": FORMAT, "run": str(src), "scene": name, "scene_dir": str(scene_dir), "mesh": mesh,
            "source": source, "units": "cm", "gt": {"objects": len(gt.assets), "assets": gt.assets,
                                                    "area_m2": gt.area, "observed_share": float(gt.observed.mean())},
            "rule": {"margin": MARGIN, "n_gt": N_GT, "n_pred": N_PRED,
                     "depth_tol": DEPTH_TOL, "seed": SEED},
            "scores": scores, "seconds": round(time.perf_counter() - tic, 1)}


COLUMNS = ("chamfer", "accuracy", "completeness", "chamfer_all", "completeness_all")


def table(docs: list[dict]) -> dict:
    """Means over the scenes scored (at least one frame)."""
    used = [d for d in docs if d["scores"]["frames_scored"] > 0]
    return {"scenes": len(used), "of": len(docs),
            **{k: float(np.mean([d["scores"][k] for d in used])) if used else None for k in COLUMNS}}


def parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="chamfer", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sources", type=Path, nargs="+", metavar="RUN|DIR")
    p.add_argument("--gso", type=Path, required=True, help="Kubric GSO assets, <gso>/<asset>/visual_geometry.obj")
    p.add_argument("--fetch", action="store_true", help="download missing assets from Kubric's public bucket")
    p.add_argument("--scenes", type=Path, help="a mesh folder's scenes: ROOT/<scene>/{scene,cams}.npz, depth_z.npy")
    p.add_argument("--mesh", default="live", help="a run's mesh (meshes/<NAME>.npz, default live)")
    p.add_argument("--redo", action="store_true", help="recompute a run's existing result")
    p.add_argument("--table", type=Path, help="also write the means over the sources to this json")
    p.add_argument("--out", type=Path, help="one source: the json (default <source>/eval/paper_chamfer_<mesh>.json)")
    return p.parse_args(argv)


def main(argv=None, wrapper=None) -> list[dict]:
    a = parse(argv)
    from dynamic_shells.post.view import write_json

    docs = []
    for src in a.sources:
        tag = a.mesh if (src / "cfg.yaml").is_file() else "frames"
        out = a.out if (a.out and len(a.sources) == 1) else src / "eval" / f"paper_chamfer_{tag}.json"
        if out.is_file() and not a.redo and tag != "frames":  # a mesh folder is always rescored
            doc = json.loads(out.read_text())
        else:
            doc = evaluate(src, a.mesh, a.gso, a.scenes, a.fetch, wrapper)
            write_json(out, doc)
        s = doc["scores"]
        print(f"[chamfer] {doc['scene']} {tag}: chamfer {s['chamfer']} cm (accuracy {s['accuracy']}, completeness "
              f"{s['completeness']}; {s['frames_missing']} frames missing, {doc['seconds']} s) -> {out}")
        docs.append(doc)
    if a.table:
        row = table(docs)
        write_json(a.table, {"format": FORMAT + "-table", "sources": [str(s) for s in a.sources], **row})
        print(f"[chamfer] table over {row['scenes']} of {row['of']} scenes: "
              + ", ".join(f"{k} {row[k]:.2f}" for k in COLUMNS if row[k] is not None))
    return docs


if __name__ == "__main__":
    raise SystemExit("run it through the entry point: python -m scripts.evaluate chamfer RUN ...")
