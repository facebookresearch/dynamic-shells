# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The paper's separation table: on the Kubric contact scenes, how often two touching objects are apart after they
separate, how often each object is intact, and both. CPU only (Embree ray casting through trimesh).

    python -m scripts.evaluate separation RUN [RUN ...] [--mesh live|causal|NAME] [--frames DIR] [--table]

Per frame, the mesh in dataset world minus its floor faces (all three vertices within `FLOOR_EPS` of the floor plane
z = 0), minus the faces with a vertex in front of the raster's near plane, is split into connected components
("pieces": faces sharing a vertex). One ray per pixel centre of the ground-truth train camera; its first hit names the
piece seen at that pixel. A piece whose visible pixels lie mostly (> 50 %) on ground-truth background is background.
For each object of a contact pair (the protocol's `kubric_apart.json`):
- intact at frame t (>= 20 mesh-covered pixels): its largest piece, background ones included, covers >= zeta of its
  mesh-covered pixels (pixels of its ground-truth mask that the mesh hits; holes are not counted against it);
- a piece holds the object when it covers >= max(20 px, 5 %) of the object's ground-truth pixels and is not background.
Per pair and frame after separation (t >= t2 of the pair; frames where an object has < 20 ground-truth pixels are not
observable): apart = each object held by some piece and no piece holds both; apart-and-intact(zeta) = apart and both
objects intact. Scene values: `apart_after` and `apart_intact_after_<zeta>`, shares of the observable (pair, frame)
instances after separation; `integrity_all_<zeta>`, the share of (object, frame) instances intact over every frame.

The paper's protocol (`--protocol strict`, the default) counts only what the input image can show. An object's
ground-truth mask is clean when it touches no image border (the object is fully in frame) and has exactly one
8-connected component of >= 20 px (no occluder splits it). A pair-frame after separation counts when both masks are
clean and more than `GAP_PX` apart (a visible gap: the smallest Euclidean distance between their pixels); an
(object, frame) instance counts for intact when its mask is clean. Scene values: `apart_strict`,
`apart_intact_strict_<zeta>`, `integrity_strict_<zeta>`. `--protocol all` counts every observable instance (the scene
values above). The table's columns: Apart, Intact (zeta) and Apart and intact (zeta), zeta = 0.9 / 0.75 / 0.5, percent
means over the scenes where Apart is defined under the protocol.

The cuts the table compares: whole sequence = the recipe's live mesh (`--mesh live`), causal = the same run's shells
torn online (`--mesh causal`, `milo/causal.py`: re-meshed at each separation), single frame = the live mesh of a run
trained with `--milo.tear-frames reference`. `--frames DIR` scores any method's meshes instead
(`DIR/meshes/frames/tNNNN.npz`, `verts` in dataset world and `faces`, one file per frame) on RUN's scene. Writes
RUN/eval/paper_separation_<mesh>.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

FORMAT = "ds-paper-separation/1"
#: A face lies on the floor when its three vertices are within this of z = 0 (Kubric world, metres).
FLOOR_EPS = 0.02
#: Thresholds on the largest piece's share of an object's mesh-covered pixels.
ZETAS = (0.9, 0.75, 0.5)
MIN_PX = 20  # an object needs this many pixels to be observed
HOLD = 0.05  # a piece holds an object with >= max(MIN_PX, HOLD x its ground-truth pixels)
GAP_PX = 5.0  # strict protocol: a pair's ground-truth masks are more than this apart (pixels)
PROTOCOLS = ("strict", "all")


# ------------------------------------------------------------------------------------------------ meshes per frame
class FrameFolder:
    """A method's meshes, one `DIR/meshes/frames/tNNNN.npz` per frame (`verts` in dataset world, `faces`)."""

    def __init__(self, root: Path, T: int):
        self.dir = Path(root) / "meshes" / "frames"
        self.T = int(T)
        missing = [t for t in range(self.T) if not (self.dir / f"t{t:04d}.npz").is_file()]
        if missing:
            raise FileNotFoundError(f"{self.dir}: {len(missing)} of {self.T} frames missing (first t{missing[0]:04d})")

    def frame(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        """(V, 3) float64 vertices (stored as float32), (F, 3) int64 faces."""
        with np.load(self.dir / f"t{int(t):04d}.npz") as z:
            return np.asarray(z["verts"], np.float32).astype(np.float64), np.asarray(z["faces"], np.int64)


class RunMesh:
    """A run's stored mesh posed at every frame in dataset world (`protocol.DatasetMesh`)."""

    def __init__(self, view, name: str):
        from dynamic_shells.eval.protocol import DatasetMesh

        self.mesh = DatasetMesh(view, name)
        self.T = int(self.mesh.T)
        self._faces = self.mesh.faces.cpu().numpy().astype(np.int64)

    def frame(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        return self.mesh.verts(int(t)).detach().cpu().numpy().astype(np.float64), self._faces


class CausalMesh:
    """The run's shells torn online (`milo/causal.py`), computed once into RUN/meshes/causal/ (run frame, resumable),
    each frame mapped to dataset world (x_dataset = N [x; 1], in float64, stored as float32)."""

    def __init__(self, view, work: Path | None = None):
        from dynamic_shells.core.poses import mesh_pose_at
        from dynamic_shells.eval.protocol import run_to_dataset
        from dynamic_shells.milo.causal import causal_tearing
        from dynamic_shells.rendering import ours

        self.T = int(view.num_frames)
        self.dir = Path(work or Path(view.path) / "meshes" / "causal")
        if not all((self.dir / f"t{t:04d}.npz").is_file() for t in range(self.T)) or not (self.dir / "meta.json").is_file():
            milo = dict(view.cfg.get("milo") or {})
            iso = float(milo.get("iso", -1.0))
            iso = ours.knobs(view.model)["tau"] if iso < 0 else iso
            causal_tearing(view.model, milo, iso, range(self.T), lambda t: mesh_pose_at(view.model, t, view.device),
                           self.dir, meta={"source_run": str(view.path), "step": view.step})
        self.N = run_to_dataset(view)[0]
        self.meta = json.loads((self.dir / "meta.json").read_text())

    def frame(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        with np.load(self.dir / f"t{int(t):04d}.npz") as z:
            v = np.asarray(z["verts"]).astype(np.float64) @ self.N[:3, :3].T + self.N[:3, 3]
            return v.astype(np.float32).astype(np.float64), np.asarray(z["faces"], np.int64)


# ------------------------------------------------------------------------------------------------ pieces
def components(faces: np.ndarray, nv: int) -> np.ndarray:
    """(F,) connected-component id per face (faces sharing a vertex), ranked by face count (0 = largest)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if len(faces) == 0:
        return np.zeros(0, np.int64)
    rows = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    cols = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    _, lab = connected_components(coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(nv, nv)),
                                  directed=False)
    fl = lab[faces[:, 0]]
    ids, inv, cnt = np.unique(fl, return_inverse=True, return_counts=True)
    rank = np.empty(len(ids), np.int64)
    rank[np.argsort(-cnt, kind="stable")] = np.arange(len(ids))
    return rank[inv]


def piece_map(V: np.ndarray, F: np.ndarray, cam) -> np.ndarray:
    """(H, W) int64: the piece (component of the floorless, near-culled mesh) hit first by each pixel centre's ray at
    `cam` (a camera whose pixel (i, j) is ground-truth pixel (i, j)), -1 = no hit."""
    import trimesh

    from dynamic_shells.milo.raster import NEAR_EPS

    W, H = int(cam.wh[0]), int(cam.wh[1])
    cp = np.full((H, W), -1, np.int64)
    if len(F) == 0:
        return cp
    keep = ~(V[F][..., 2] < FLOOR_EPS).all(1)
    w2c = np.asarray(cam.w2c.detach().cpu().numpy() if torch.is_tensor(cam.w2c) else cam.w2c, np.float64)
    zc = V @ w2c[2, :3] + w2c[2, 3]
    keep &= (zc[F] > NEAR_EPS).all(1)
    F2 = F[keep]
    if len(F2) == 0:
        return cp
    comp = components(F2, int(V.shape[0]))
    K = np.asarray(cam.K.detach().cpu().numpy() if torch.is_tensor(cam.K) else cam.K, np.float64)
    jj, ii = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    d_cam = np.stack([(jj - K[0, 2]) / K[0, 0], (ii - K[1, 2]) / K[1, 1], np.ones_like(jj)], -1).reshape(-1, 3)
    R, tr = w2c[:3, :3], w2c[:3, 3]
    origin = -R.T @ tr
    dirs = d_cam @ R  # R^T d per row
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    hit = trimesh.Trimesh(V, F2, process=False).ray.intersects_first(np.repeat(origin[None], len(dirs), 0), dirs)
    hit = hit.reshape(H, W)
    ok = hit >= 0
    cp[ok] = comp[hit[ok]]
    return cp


# ------------------------------------------------------------------------------------------------ score
def clean_mask(mask: np.ndarray) -> bool:
    """The object is fully in frame and not split: its mask touches no image border and has exactly one
    8-connected component of >= MIN_PX pixels."""
    from scipy.ndimage import label

    if not mask.any() or mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        return False
    lab, _ = label(mask, structure=np.ones((3, 3), int))
    return int((np.bincount(lab.ravel())[1:] >= MIN_PX).sum()) == 1


def gap_px(mi: np.ndarray, mj: np.ndarray) -> float | None:
    """The smallest Euclidean distance (pixels) from a pixel of `mj` to the nearest pixel of `mi`; None if one is
    empty."""
    from scipy.ndimage import distance_transform_edt

    return float(distance_transform_edt(~mi)[mj].min()) if mi.any() and mj.any() else None


def score(meshes, gt, events: list[dict], T: int) -> dict | None:
    """The scene values of the module doc. `meshes.frame(t)` -> (V, F) in dataset world; `gt.seg(t)` (H, W) instance
    ids (0 = background, k + 1 = object k), `gt.cam(t)` the ground-truth camera; `events`: the scene's contact pairs
    ({"pair": [i, j], "t2": first frame apart, ...}). None without a pair."""
    pairs, seen = [], set()
    for e in events or []:
        if tuple(e["pair"]) not in seen:
            seen.add(tuple(e["pair"]))
            pairs.append(e)
    if not pairs:
        return None
    objs = sorted({o for e in pairs for o in e["pair"]})
    integ = {o: {} for o in objs}
    hold, gap, clean = {}, {}, {}
    for t in range(T):
        seg = np.asarray(gt.seg(t))
        for e in pairs:
            i, j = e["pair"]
            gap[(i, j, t)] = gap_px(seg == i + 1, seg == j + 1)
        for o in objs:
            clean[(o, t)] = clean_mask(seg == o + 1)
        V, F = meshes.frame(t)
        cp = piece_map(V, F, gt.cam(t))
        vis = cp >= 0
        cids, cnt = np.unique(cp[vis], return_counts=True)
        onbg = np.bincount(np.searchsorted(cids, cp[vis & (seg == 0)]), minlength=len(cids)) if len(cids) else []
        bg = {int(c) for c, n, b in zip(cids, cnt, onbg) if b > 0.5 * n}
        for o in objs:
            mk = seg == o + 1
            n = int(mk.sum())
            c, k = np.unique(cp[mk & vis], return_counts=True)
            cov = int(k.sum())
            if cov >= MIN_PX:
                integ[o][t] = float(k.max() / cov)  # the largest piece's share of the object's mesh-covered pixels
            hold[(o, t)] = None if n < MIN_PX else {int(x) for x, y in zip(c, k)
                                                    if y >= max(MIN_PX, HOLD * n) and int(x) not in bg}
    ia = [v for o in objs for v in integ[o].values()]
    ia_strict = [v for o in objs for t, v in integ[o].items() if clean[(o, t)]]
    ap, iaft, ap_strict = [], [], []
    api = {z: [] for z in ZETAS}
    api_strict = {z: [] for z in ZETAS}
    for e in pairs:
        i, j = e["pair"]
        for t in range(e["t2"], T):
            for o in (i, j):
                if t in integ[o]:
                    iaft.append(integ[o][t])
            hi, hj = hold.get((i, t)), hold.get((j, t))
            if hi is None or hj is None:
                continue  # not observable
            apart = bool(hi) and bool(hj) and not (hi & hj)
            ap.append(apart)
            both = {z: apart and integ[i].get(t, 0.0) >= z and integ[j].get(t, 0.0) >= z for z in ZETAS}
            for z in ZETAS:
                api[z].append(both[z])
            g = gap[(i, j, t)]
            if g is not None and g > GAP_PX and clean[(i, t)] and clean[(j, t)]:
                ap_strict.append(apart)
                for z in ZETAS:
                    api_strict[z].append(both[z])
    mean = lambda x: (sum(x) / len(x)) if x else None  # noqa: E731
    out = {"objects": len(objs), "pairs": len(pairs), "apart_after": mean(ap), "n_after": len(ap),
           "n_obj_frames": len(ia), "largest_share_mean": mean(ia), "apart_strict": mean(ap_strict),
           "n_strict": len(ap_strict), "n_obj_frames_strict": len(ia_strict)}
    for z in ZETAS:
        out[f"integrity_all_{z}"] = mean([v >= z for v in ia])
        out[f"integrity_after_{z}"] = mean([v >= z for v in iaft])
        out[f"apart_intact_after_{z}"] = mean(api[z])
        out[f"integrity_strict_{z}"] = mean([v >= z for v in ia_strict])
        out[f"apart_intact_strict_{z}"] = mean(api_strict[z])
    return out


#: The table's columns per protocol: (header, scene value); the first defines the scenes a row averages over.
COLUMNS = {
    "strict": [("apart", "apart_strict")] + [(f"intact_{z}", f"integrity_strict_{z}") for z in ZETAS]
    + [(f"apart_intact_{z}", f"apart_intact_strict_{z}") for z in ZETAS],
    "all": [("apart", "apart_after")] + [(f"intact_{z}", f"integrity_all_{z}") for z in ZETAS]
    + [(f"apart_intact_{z}", f"apart_intact_after_{z}") for z in ZETAS],
}


def table(docs: list[dict], protocol: str = "strict") -> dict:
    """The table row of `docs` (one per scene): percent means over the scenes where Apart is defined."""
    cols = COLUMNS[protocol]
    used = [d for d in docs if (d.get("scores") or {}).get(cols[0][1]) is not None]
    row = {h: 100.0 * float(np.mean([d["scores"][k] for d in used])) if used else None for h, k in cols}
    return {"protocol": protocol, "scenes": len(used), "of": len(docs), **row}


def evaluate(run: Path, mesh: str = "live", frames_dir: Path | None = None, wrapper=None, data_dir=None) -> dict:
    from dynamic_shells.eval import protocol

    tic = time.perf_counter()
    view = protocol.open_run(run, wrapper, **({"data_dir": data_dir} if data_dir else {}))
    if protocol.protocol_dataset(view.dataset) != "movif":
        raise ValueError(f"{run}: separation scores Kubric MOVi-F scenes, not {view.dataset}")
    root, gt_dir = protocol.data_root(view)
    S = protocol.scene("movif", view.scene, root, gt_dir=gt_dir)
    gt = protocol.movif_gt(S, wrapper)
    events = protocol.load("kubric_apart")["scenes"].get(str(view.scene)) or []
    if frames_dir is not None:
        meshes, source = FrameFolder(frames_dir, S.T), f"frames of {frames_dir}"
    elif mesh == "causal":
        meshes = CausalMesh(view)
        source = f"causal tearing of the run's shells ({len(meshes.meta.get('changes', []))} connectivity changes)"
    else:
        meshes, source = RunMesh(view, mesh), f"meshes/{mesh}.npz posed at every frame"
    if meshes.T != S.T:
        raise ValueError(f"{run}: {meshes.T} mesh frames, the scene has {S.T}")
    scores = score(meshes, gt, events, S.T)
    return {"format": FORMAT, "run": str(run), "dataset": view.dataset, "scene": str(view.scene),
            "mesh": "frames" if frames_dir is not None else mesh, "source": source, "scores": scores,
            "note": None if scores is not None else "no contact pair in kubric_apart.json",
            "rule": {"floor_eps": FLOOR_EPS, "zetas": list(ZETAS), "min_px": MIN_PX, "hold": HOLD, "gap_px": GAP_PX},
            "seconds": round(time.perf_counter() - tic, 1)}


def parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="separation", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", type=Path, nargs="+", metavar="RUN")
    p.add_argument("--mesh", default="live", help="the run's mesh (meshes/<NAME>.npz), or `causal` (default live)")
    p.add_argument("--frames", type=Path, help="score DIR/meshes/frames/tNNNN.npz (dataset world) on RUN's scene")
    p.add_argument("--data-dir", type=Path, help="the scene's data (default cfg.yaml's)")
    p.add_argument("--redo", action="store_true", help="recompute existing results")
    p.add_argument("--table", type=Path, help="also write the table row over the runs (their means) to this json")
    p.add_argument("--protocol", choices=PROTOCOLS, default="strict",
                   help="the table's counting: strict (the paper's: visible gap, objects fully in frame and unsplit) "
                        "or all (every observable instance)")
    p.add_argument("--out", type=Path, help="one run: the json (default RUN/eval/paper_separation_<mesh>.json)")
    return p.parse_args(argv)


def main(argv=None, wrapper=None) -> list[dict]:
    a = parse(argv)
    from dynamic_shells.post.view import write_json

    tag = "frames" if a.frames else a.mesh
    docs = []
    for run in a.runs:
        out = a.out if (a.out and len(a.runs) == 1) else run / "eval" / f"paper_separation_{tag}.json"
        doc = json.loads(out.read_text()) if out.is_file() and not a.redo and not a.frames else None
        if doc is not None and doc["scores"] is not None and "apart_strict" not in doc["scores"]:
            doc = None  # written before the strict protocol: rescored
        if doc is None:
            doc = evaluate(run, a.mesh, a.frames, wrapper, a.data_dir)
            write_json(out, doc)
        s = doc["scores"] or {}
        print(f"[separation] {doc['scene']} {tag}: apart {s.get('apart_strict')} (all: {s.get('apart_after')}), "
              f"apart+intact(0.75) {s.get('apart_intact_strict_0.75')} ({doc['seconds']} s) -> {out}")
        docs.append(doc)
    if a.table:
        row = table(docs, a.protocol)
        write_json(a.table, {"format": FORMAT + "-table", "mesh": tag, "runs": [str(r) for r in a.runs], **row})
        print(f"[separation] {a.protocol} table over {row['scenes']} of {row['of']} scenes: "
              + ", ".join(f"{h} {row[h]:.1f}" for h, _ in COLUMNS[a.protocol] if row[h] is not None))
    return docs


if __name__ == "__main__":
    raise SystemExit("run it through the entry point: python -m scripts.evaluate separation RUN ...")
