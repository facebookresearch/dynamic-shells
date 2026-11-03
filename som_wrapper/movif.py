# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""MOVi-F (movif-bench v1) under SoM: the scene layouts, the ground truth of a run and its gaussians'
3D tracks for the benchmark queries.

    python -m som_wrapper.movif layout V1 ROOT DATASET [--scenes A,B]   # ROOT/<scene>/: SoM iPhone layout + movif.json
    G = ground_truth(view)          # MovifGT, in the run's world frame (its checkpoint normalisation)
    gauss_tracking(view)            # gauss.json `tracking` of the run's gaussians, movif-v1

Datasets (DATASETS): `movif` trains on Depth Anything v1 disparity (movif-bench's depth_da1, l2-fit to GT disparity),
`movif_gtd` on GT disparity 1/z; both on BootsTAPIR 2D tracks, the GT cameras and mask_all (seg != 0).
A layout is SoM's iPhone layout of a V1 scene (docs/data/kubric.md), plus `movif.json`, the marker
that `som_wrapper.api.check_data` asserts (its "dataset" must be the run's) and the GT's address. It is shared and
permanent: SoM writes flow3d_preprocessed/cache into its data dir, so a task trains on a staged copy with a private
cache, never in place.

V1 (`scripts.data.kubric_benchmark`, docs/data/kubric.md): scenes/<s>/{scene.npz, cams.npz (OpenCV, raster K with cx = W/2), depth_z.npy,
rgb/}, gt/<s>/{queries.npz, gt.npz}, inputs/{depth_da1,tracks2d_bootstapir}/<s>/. Pitfalls handled here: MOVi-F depth
is ray distance (depth_z.npy holds z); the 256 px non-RGB layers (depth, normals, segmentation, GT queries) sit at
raster (j + 0.25, i + 0.25) for stored pixel (i, j), where a render's pixel centre is at (j + 0.5, i + 0.5): render at
`MovifGT.cam(t)` (principal point + 0.25) and pixel (i, j) is the GT's pixel (i, j); SoM's validator needs one dummy
keypoint file; the run's normalisation is its checkpoint's (the view's `scene_norm`), never a data dir's cache.
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dynamic_shells.post import gt as gt_metrics

DATASETS = {"movif": "depth_da1", "movif_gtd": "depth_gt"}  # dataset -> its depth input
MARKER = "movif.json"
FPS = 12  # MOVi-F: 24 frames in 2 s
PIXEL_OFFSET = 0.25  # stored pixel (i, j) of a non-RGB layer lies at raster (j + 0.25, i + 0.25)
TOL = 1e-4  # normalised cams.npz vs the run's cameras (float32 storage is ~1e-6)


def frame(t):
    return f"0_{t:05d}"


# ---------------------------------------------------------------------------------------------- layouts
def _camera_json(K, w2c, w, h):
    assert K[0, 0] == K[1, 1] and K[0, 1] == 0
    R = w2c[:3, :3]
    return {"orientation": R.tolist(), "position": (-R.T @ w2c[:3, 3]).tolist(), "focal_length": float(K[0, 0]),
            "principal_point": [float(K[0, 2]), float(K[1, 2])], "image_size": [w, h], "skew": 0.0,
            "pixel_aspect_ratio": 1.0, "radial_distortion": [0.0, 0.0, 0.0], "tangential_distortion": [0.0, 0.0]}


def write_layout(v1, scene, dataset, dst) -> Path:
    """dst = SoM's iPhone layout of v1 scene `scene` for `dataset` (camera_type original, depth_type
    depth_anything_colmap) + movif.json; built in dst.partial and renamed. Frames are 0_00000..0_00023 (compute_tracks'
    names); 2D tracks are symlinks to v1's tracks2d_bootstapir; an empty val split; no flow3d_preprocessed/cache."""
    v1, dst = Path(v1).resolve(), Path(dst)
    src, depth = v1 / "scenes" / scene, DATASETS[dataset]
    tracks_dir = v1 / "inputs" / "tracks2d_bootstapir" / scene
    disp_src = v1 / "inputs" / "depth_da1" / scene / "disp.npy" if depth == "depth_da1" else src / "depth_z.npy"
    cams = np.load(src / "cams.npz")
    masks = (np.load(src / "scene.npz")["seg"] != 0).astype(np.uint8) * 255  # mask_all
    T, H, W = masks.shape
    disp = np.load(disp_src) if depth == "depth_da1" else 1.0 / np.load(disp_src)  # GT: float32 1/z, z in [0.37, 51.4]
    assert disp.shape == (T, H, W), disp.shape
    part = dst.with_name(dst.name + ".partial")
    shutil.rmtree(part, ignore_errors=True)
    pre = part / "flow3d_preprocessed"
    dirs = {k: part / k for k in ("rgb/1x", "camera", "splits", "keypoint/2x/train")}
    dirs.update({k: pre / k / "1x" for k in ("track_anything", "aligned_depth_anything_colmap", "2d_tracks")})
    for d in dirs.values():
        d.mkdir(parents=True)
    names = [frame(t) for t in range(T)]
    for t, n in enumerate(names):
        rgb = np.asarray(Image.open(src / "rgb" / f"{t:05d}.png").convert("RGB"))
        Image.fromarray(np.dstack([rgb, np.full((H, W), 255, np.uint8)])).save(dirs["rgb/1x"] / f"{n}.png")
        Image.fromarray(masks[t]).save(dirs["track_anything"] / f"{n}.png")
        np.save(dirs["aligned_depth_anything_colmap"] / f"{n}.npy", disp[t].astype(np.float32))
        (dirs["camera"] / f"{n}.json").write_text(json.dumps(_camera_json(cams["K"], cams["w2c"][t], W, H), indent=2))
        for m in names:
            out = dirs["2d_tracks"] / f"{n}_{m}.npy"
            out.symlink_to((tracks_dir / out.name).resolve(strict=True))
        # SoM's in-mask squeeze breaks on a frame with < 2 query tracks, and its trainer casts query-frame tracks to
        # int64 pixels: they must be the integer grid
        xy = np.load(dirs["2d_tracks"] / f"{n}_{n}.npy")[:, :2]
        assert len(xy) >= 2 and np.array_equal(xy, np.round(xy)), n
    split = {"frame_names": names, "time_ids": list(range(T)), "camera_ids": [0] * T}
    (dirs["splits"] / "train.json").write_text(json.dumps(split))
    (dirs["splits"] / "val.json").write_text(json.dumps({"frame_names": [], "time_ids": [], "camera_ids": []}))
    (part / "extra.json").write_text(json.dumps({"fps": FPS}))  # the only field SoM reads
    # one dummy keypoint (vis 1) so iPhoneDatasetKeypointView and the Validator run; stored at half resolution
    (dirs["keypoint/2x/train"] / f"{names[0]}.json").write_text(json.dumps([[W / 4, H / 4, 1.0]]))
    marker = {"format": "ds-movif/1", "dataset": dataset, "scene": scene, "depth": depth, "v1": str(v1),
              "scene_dir": str(src), "gt_dir": str(v1 / "gt" / scene),
              "inputs": {"depth": str(disp_src), "tracks2d": str(tracks_dir), "mask": "scene.npz seg != 0",
                         "cams": str(src / "cams.npz")},
              "pixel_offset": PIXEL_OFFSET, "frames": T, "wh": [W, H]}
    (part / MARKER).write_text(json.dumps(marker, indent=1))
    if dst.exists():
        shutil.rmtree(dst)
    part.rename(dst)
    return dst


def read_marker(data_dir) -> dict:
    return json.loads((Path(data_dir) / MARKER).read_text())


# ---------------------------------------------------------------------------------------------- ground truth
def _np(x, dtype=np.float64):
    return x.detach().cpu().numpy().astype(dtype) if torch.is_tensor(x) else np.asarray(x, dtype)


def normalize_w2c(w2c, scale, transfm):
    """SoM's scene normalisation of raw w2cs (iphone_dataset.py:452-455), float64."""
    n = _np(w2c) @ np.linalg.inv(_np(transfm))
    n[..., :3, 3] /= scale
    return n


def solve_norm(w2c_run, w2c_raw) -> dict:
    """{scale, transfm} with normalize_w2c(w2c_raw) = w2c_run (the eval branch's ckpt_norm): R_run = R_raw R_T^T and
    s t_run + R_run t_T = t_raw."""
    run, raw = _np(w2c_run), _np(w2c_raw)
    U, _, Vh = np.linalg.svd((run[:, :3, :3].transpose(0, 2, 1) @ raw[:, :3, :3]).mean(0))
    A = np.concatenate([run[:, :3, 3:], run[:, :3, :3]], -1).reshape(-1, 4)
    sol = np.linalg.lstsq(A, raw[:, :3, 3].reshape(-1), rcond=None)[0]
    transfm = np.eye(4)
    transfm[:3, :3], transfm[:3, 3] = U @ Vh, sol[1:]
    return {"scale": float(sol[0]), "transfm": transfm}


class MovifGT:
    """A v1 scene's ground truth in a run's world frame, x_run = (transfm @ [x; 1])[:3] / scale. Maps are CPU torch
    tensors on the GT's pixel grid (render at `cam(t)`); tracks are numpy."""

    def __init__(self, scene_dir, gt_dir, scale, transfm, cams):
        self.scene_dir, self.gt_dir = Path(scene_dir), Path(gt_dir)
        self.scale, self.transfm = float(scale), _np(transfm)
        self.cams = cams  # [t] -> the run's Cam of frame t
        with np.load(self.scene_dir / "cams.npz") as c:
            self.K_raw, self.w2c_raw = c["K"], c["w2c"]
        self.num_frames = len(self.w2c_raw)
        self.norm_source = "given"
        self._layers = {}

    def _layer(self, key):
        if key not in self._layers:
            if key == "depth_z":
                self._layers[key] = np.load(self.scene_dir / "depth_z.npy")
            else:
                with np.load(self.scene_dir / "scene.npz") as s:
                    self._layers[key] = s[key]
        return self._layers[key]

    def cam(self, t):
        """Frame t's camera with the principal point moved by 0.5 - 0.25 px: its render pixel (i, j) is the ray of GT
        pixel (i, j)."""
        c = self.cams[t]
        K = c.K.clone() if torch.is_tensor(c.K) else np.array(c.K, np.float64)
        K[0, 2] += 0.5 - PIXEL_OFFSET
        K[1, 2] += 0.5 - PIXEL_OFFSET
        return c._replace(K=K)

    def depth(self, t) -> torch.Tensor:
        """(H, W) float32 z in run units, 0 = invalid."""
        z = self._layer("depth_z")[t].astype(np.float64) / self.scale
        return torch.from_numpy(np.where(np.isfinite(z) & (z > 0), z, 0.0).astype(np.float32))

    def normal(self, t) -> torch.Tensor:
        """(H, W, 3) float32 unit normals in frame t's OpenCV camera frame (MOVi-F stores them in the world frame)."""
        n = self._layer("normal_u16")[t] / 65535.0 * 2 - 1
        n = n @ self.w2c_raw[t, :3, :3].T  # a rotation: the run's frame has the same camera-frame normals
        return torch.from_numpy((n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)).astype(np.float32))

    def seg(self, t) -> torch.Tensor:
        """(H, W) int64: 0 = background (dome, floor), k + 1 = instance k."""
        return torch.from_numpy(self._layer("seg")[t].astype(np.int64))

    def to_run(self, x) -> np.ndarray:
        xh = np.concatenate([_np(x), np.ones((*np.shape(x)[:-1], 1))], -1)
        return (xh @ self.transfm.T)[..., :3] / self.scale

    def to_kubric(self, x) -> np.ndarray:
        """(..., 3) run frame -> Kubric world (the inverse normalisation: inv(transfm) [s x; 1])."""
        xh = np.concatenate([self.scale * _np(x), np.ones((*np.shape(x)[:-1], 1))], -1)
        return (xh @ np.linalg.inv(self.transfm).T)[..., :3]

    def kubric_tracks(self) -> dict:
        """The benchmark's GT as stored (Kubric world, float32 xyz), with cams.npz's K and w2c."""
        if "tracks" not in self._layers:
            with np.load(self.gt_dir / "queries.npz") as q, np.load(self.gt_dir / "gt.npz") as g:
                tr = {"query": q["query"], "pix": q["pix"], **{k: g[k] for k in ("xyz", "uv", "vis", "moving")}}
            self._layers["tracks"] = {**tr, "K": self.K_raw, "w2c": self.w2c_raw}
        return self._layers["tracks"]

    def tracks(self) -> dict:
        """{query (N, 3) float [t_q, x, y] raster (x = j + 0.25), pix (N, 2) int [i, j] at t_q, xyz (N, T, 3)
        float64 run frame, uv (N, T, 2) raster, vis, moving (N, T) bool, K (3, 3) raster, w2c (T, 4, 4) run frame}."""
        k = self.kubric_tracks()
        w2c = normalize_w2c(self.w2c_raw, self.scale, self.transfm)
        return {**k, "xyz": self.to_run(k["xyz"]), "w2c": w2c}

    def score(self, pred_xyz, pred_vis=None) -> dict:
        """movif-v1 scores of run-frame tracks (N, T, 3), in Kubric units, as gauss.json's `tracking` dict."""
        return tracking_dict(gt_metrics.track_metrics(self.to_kubric(pred_xyz), self.kubric_tracks(), pred_vis))


def tracking_dict(m) -> dict:
    """gt.track_metrics' movif-v1 scores (%) -> gauss.json's `tracking` (fractions, as SoM's iPhone
    eval)."""
    def split(s):
        return {"epe": m[f"epe_{s}"], "pck_5cm": m[f"d5_{s}"] / 100, "pck_10cm": m[f"d10_{s}"] / 100, "n": m[f"n_{s}"]}

    return {"epe": m["epe_all"], "pck_5cm": m["d5_all"] / 100, "pck_10cm": m["d10_all"] / 100,
            "aj": m["aj"] / 100 if "aj" in m else None, "avg_pck": m["davg"] / 100,
            "occ_acc": m["oa"] / 100 if "oa" in m else None, "by_split": {s: split(s) for s in gt_metrics.SPLITS},
            "protocol": "movif-v1", "finite": m["finite"]}


def layout_dir(view) -> Path:
    """The run's MOVi-F layout: cfg's data dir if it holds the marker (a staged copy links it), else the dataset's."""
    d = Path(view.cfg.get("data", {}).get("data_dir") or "")
    if (d / MARKER).is_file():
        return d
    from dynamic_shells.plugin import recipe  # lazily, so that this module stands without it

    return Path(recipe.scene_dir(view.dataset, view.scene))


def _norm_candidates(view, scene_norm):
    """The run's normalisation, best first: given, the run's own (RUN/scene_norm_dict.pth, which SoM training copies
    from its private cache), the view's, then one solved from the view's cameras (float32: ~1e-6 off)."""
    if scene_norm is not None:
        yield "given", scene_norm
    p = Path(view.path) / "scene_norm_dict.pth"
    if p.is_file():
        yield str(p), torch.load(p, map_location="cpu", weights_only=False)
    if getattr(view, "scene_norm", None) is not None:
        yield "view.scene_norm", view.scene_norm
    yield "solved", None


def ground_truth(view, data_dir=None, scene_norm=None) -> MovifGT:
    """The run's GT: cameras from the view, in the first candidate normalisation (`_norm_candidates`) that maps cams.npz
    onto them; `G.norm_source` says which."""
    marker = read_marker(data_dir or layout_dir(view))
    if marker["dataset"] != view.dataset or marker["scene"] != view.scene:
        raise ValueError(f"{view.path}: a {view.dataset} run of {view.scene}, its layout is {marker['dataset']} "
                         f"{marker['scene']}")
    cams = [c[0] for c in view.cameras("train")]
    if [c.t for c in cams] != list(range(len(cams))):
        raise ValueError(f"{view.path}: train cameras are not one per frame in frame order")
    w2c_run = np.stack([_np(c.w2c) for c in cams])
    with np.load(Path(marker["scene_dir"]) / "cams.npz") as c:
        K_raw, w2c_raw = c["K"], c["w2c"]
    df = max(float(np.abs(_np(c.K)[[0, 1], [0, 1]] - K_raw[[0, 1], [0, 1]]).max()) for c in cams)
    tried = []
    for source, norm in _norm_candidates(view, scene_norm):
        norm = norm or solve_norm(w2c_run, w2c_raw)
        res = float(np.abs(normalize_w2c(w2c_raw, float(norm["scale"]), norm["transfm"])[:, :3] - w2c_run[:, :3]).max())
        if len(cams) == len(w2c_raw) and res < TOL and df < TOL * K_raw[0, 0]:
            G = MovifGT(marker["scene_dir"], marker["gt_dir"], norm["scale"], norm["transfm"], cams)
            G.norm_source = source
            return G
        tried.append(f"{source}: w2c residual {res:.1e}")
    raise ValueError(f"{view.path}: the run's cameras are not cams.npz under any normalisation ({len(cams)}/"
                     f"{len(w2c_raw)} frames, focal {df:.1e}; {'; '.join(tried)})")


# ---------------------------------------------------------------------------------------------- gaussian tracks
@torch.no_grad()
def predict_tracks(view, G, model=None) -> np.ndarray:
    """(N, T, 3) float64 run-frame tracks of every GT query. `model` (default view.model,
    the gaussians; a posed mesh with the same render contract also works) renders SoM-style: per query frame t one
    render at G.cam(t) with every target (target_ts = arange(T), target_w2cs = the run's cameras), tracks_3d read at
    each query's own pixel (no interpolation), mapped to the world by inv(w2c) of the target."""
    model = view.model if model is None else model
    q = G.kubric_tracks()["query"].astype(np.float64)
    T, (W, H) = G.num_frames, G.cams[0].wh
    w2cs = getattr(model, "w2cs", None)  # SoM's checkpoint cameras, = the view's
    if w2cs is None:
        w2cs = torch.stack([torch.as_tensor(c.w2c) for c in G.cams]).float()
        w2cs = w2cs.to("cuda" if torch.cuda.is_available() else "cpu")
    dev = w2cs.device
    c2w = torch.linalg.inv(w2cs.double())
    t_q, ji = q[:, 0].astype(int), q[:, 1:] - PIXEL_OFFSET  # (j, i): the stored pixel of each query
    if not (np.array_equal(ji, np.round(ji)) and (ji >= 0).all() and (ji < [W, H]).all()):
        raise ValueError(f"queries are not on the stored grid: raster index + {PIXEL_OFFSET} inside {W}x{H}")
    ji = ji.astype(np.int64)
    xn = np.zeros((len(q), T, 3))
    model.training = False
    for t in np.unique(t_q):
        sel = np.flatnonzero(t_q == t)
        K = torch.as_tensor(G.cam(int(t)).K).to(device=dev, dtype=w2cs.dtype)[None]
        out = model.render(int(t), w2cs[t:t + 1], K, (W, H), target_ts=torch.arange(T, device=dev), target_w2cs=w2cs)
        j, i = torch.from_numpy(ji[sel]).to(dev).T
        x = out["tracks_3d"][0].reshape(H, W, T, 3)[i, j].double()  # (n, T, 3), target-camera frames
        xn[sel] = (torch.einsum("tij,ntj->nti", c2w[:, :3, :3], x) + c2w[:, :3, 3]).cpu().numpy()
    return xn


def gauss_tracking(view, G=None) -> dict:
    """gauss.json `tracking` of a MOVi-F run: its gaussians' tracks of the GT queries, scored movif-v1."""
    G = G or ground_truth(view)
    return G.score(predict_tracks(view, G))


# ---------------------------------------------------------------------------------------------- CLI
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    lay = sub.add_parser("layout", help="write ROOT/<scene>/ for every v1 scene (or --scenes); existing ones are kept")
    lay.add_argument("v1", type=Path)
    lay.add_argument("root", type=Path)
    lay.add_argument("dataset", choices=sorted(DATASETS))
    lay.add_argument("--scenes", default="", help="comma-separated (default: V1/scenes.txt)")
    lay.add_argument("--force", action="store_true", help="rewrite existing layouts")
    a = p.parse_args(argv)
    scenes = a.scenes.split(",") if a.scenes else (a.v1 / "scenes.txt").read_text().split()
    for s in scenes:
        dst = a.root / s
        if (dst / MARKER).is_file() and not a.force:
            print(f"{dst}: exists", flush=True)
            continue
        print(write_layout(a.v1, s, a.dataset, dst), flush=True)
    os.sync()


if __name__ == "__main__":
    main()
