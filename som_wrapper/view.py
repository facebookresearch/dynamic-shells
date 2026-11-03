# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""SoM's run view (`dynamic_shells/post/view.py`): a run's checkpoint with its modules, its train
cameras straight from the checkpoint and every other camera, image and depth from its data dir normalised into the
checkpoint's frame, SoM's metric classes, and SoM's keypoint evaluation of the gaussians or
of a mesh in their place.

    from som_wrapper import view; v = view.load(RUN)

Training recomputes the scene normalisation (`load_from_cache: false`), so the data dir's cached one can be another
frame. `scene_norm` is the run's own RUN/scene_norm_dict.pth when training wrote one; otherwise the cached one when
it maps the raw train cameras onto the checkpoint's to 1e-4 (NVIDIA's near-parallel rig makes the solve
ill-conditioned), else solved from them.
"""

from __future__ import annotations

import functools
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import torch

from som_wrapper import som  # noqa: F401  (puts SoM's flow3d on sys.path)
from flow3d.data import get_train_val_datasets
from flow3d.data.utils import SceneNormDict

from dynamic_shells.core.poses import pose_at
from dynamic_shells.milo import raster
from dynamic_shells.milo.spec import load_mesh
from dynamic_shells.plugin import module
from dynamic_shells.post.view import Cam, NotApplicable, Shot
from som_wrapper.data import dataset_from_train_cfg
from som_wrapper.run import build_cfg, load_run

#: A cached normalisation that maps the raw train cameras onto the checkpoint's this well is kept.
NORM_TOL = 1e-4
EVALUATE_IPHONE = som.SOM / "scripts" / "evaluate_iphone.py"
#: evaluate_iphone.py's printed means -> gauss.json's tracking keys.
TRACK_KEYS = {"3D tracking EPE": "epe", "3D tracking PCK (5cm)": "pck_5cm", "3D tracking PCK (10cm)": "pck_10cm",
              "2D tracking AJ": "aj", "2D tracking avg PCK": "avg_pck", "2D tracking occlusion accuracy": "occ_acc"}
MOVIF = ("movif", "movif_gtd")


def load(run, step: str = "last", device=None, data_dir=None, bg_pose: str | None = None) -> "SomView":
    if bg_pose is not None:
        raise ValueError("bg_pose: SoM has one static background for every frame; it applies to D3DGS runs")
    return SomView(Path(run), step, device, data_dir)


def _meta(path: Path, raw: dict) -> dict:
    try:
        from dynamic_shells.core.runmeta import read_meta
    except ImportError:  # no runmeta: the identity from cfg.yaml's own keys
        return {"dataset": raw.get("dataset") or raw.get("data_subcommand", "iphone"),
                "scene": raw.get("scene") or Path(raw["data"]["data_dir"]).name}
    return read_meta(path)


def data_dir_of(raw: dict, meta: dict) -> Path:
    """The persistent listed scene dir when present, else cfg's data dir.

    Training records a node-local staged path in cfg.yaml. That path can later exist only partially on a reused worker,
    so mere directory existence is not evidence that post-processing may read it.
    """
    d = Path(raw["data"]["data_dir"])
    try:
        from dynamic_shells.plugin.recipe import scene_dir

        listed = Path(scene_dir(meta["dataset"], meta["scene"]))
        if listed.is_dir():
            return listed
    except Exception:  # noqa: BLE001  (no recipe yet, or an unlisted scene)
        pass
    if d.is_dir():
        return d
    root = os.environ.get("SOM_DATA_ROOT")  # a directory with every scene's data
    return Path(root) / d.name if root and (Path(root) / d.name).is_dir() else d


def residual(norm, raw_w2cs: torch.Tensor, w2cs: torch.Tensor) -> float:
    n = raw_w2cs @ torch.linalg.inv(norm["transfm"].double())
    n[:, :3, 3] /= norm["scale"]
    return float((n[:, :3] - w2cs[:, :3]).abs().max())


def solve_norm(raw_w2cs: torch.Tensor, w2cs: torch.Tensor) -> SceneNormDict:
    """The normalisation mapping `raw_w2cs` onto `w2cs` (normalised = raw @ inv(transfm), translation / scale)."""
    U, _, Vh = torch.linalg.svd((w2cs[:, :3, :3].mT @ raw_w2cs[:, :3, :3]).mean(0))
    A = torch.cat([w2cs[:, :3, 3:], w2cs[:, :3, :3]], -1).reshape(-1, 4)
    s, *t = torch.linalg.lstsq(A, raw_w2cs[:, :3, 3].reshape(-1, 1)).solution[:, 0].tolist()
    transfm = torch.eye(4)
    transfm[:3, :3], transfm[:3, 3] = (U @ Vh).float(), torch.tensor(t)
    return SceneNormDict(scale=s, transfm=transfm)


class SomView:
    upstream = "som"
    bg_pose = None  # one static background: nothing to choose

    def __init__(self, path: Path, step: str = "last", device=None, data_dir=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        # The mesh terms need milo, which only the trainer builds; nothing here reads them.
        mods = [m for m in module.discover() if m.group != "mesh"]
        self.run = load_run(path, step, self.device, modules=mods)
        self.run.model.training = False
        self.path, self.raw, self.model = Path(path), self.run.raw, self.run.model
        self.cfg = self.raw
        meta = _meta(self.path, self.raw)
        self.dataset, self.scene = meta["dataset"], meta["scene"]
        self.step = int(self.run.ckpt.get("global_step", 0))
        self.active = frozenset(m.name for m in module.activate(build_cfg(self.raw), module.discover()))
        self.num_frames = int(self.model.num_frames)
        self.data_dir = Path(data_dir) if data_dir else data_dir_of(self.raw, meta)
        self.w2cs, self.Ks = (self.run.ckpt["model"][k].float().to(self.device) for k in ("w2cs", "Ks"))
        name = {"iphone": "som-iphone", "nvidia": "som-nvidia"}.get(
            self.dataset, "movif-tracks" if self.dataset in MOVIF else f"som-{self.dataset}")
        self.protocol = {"name": name, "split": "val", "lpips_net": "alex",
                         "mask": "covisible" if self.dataset == "iphone" else "valid*covisible",
                         "renderers": ["own"], "headline": "own", "deterministic": False,
                         "quantize": self.dataset == "iphone",  # evaluate_iphone.py reads 8-bit PNGs
                         "matmul_precision": "high"}  # scripts/train.py's, under which training validated

    # --- frames, poses, cameras -------------------------------------------------------------------------------
    def poses(self, t):
        return pose_at(self.model, t, self.device)

    @functools.cached_property
    def scene_norm(self) -> dict:
        own = self.path / "scene_norm_dict.pth"  # written by training
        if own.is_file():
            norm = torch.load(own, map_location="cpu", weights_only=False)
            return {"scale": float(norm["scale"]), "transfm": norm["transfm"].float(), "source": "run",
                    "residual": None}
        eye = SceneNormDict(scale=1.0, transfm=torch.eye(4))
        raw = dataset_from_train_cfg(self.raw, data_dir=str(self.data_dir), scene_norm_dict=eye,
                                     skip_load_imgs=True).w2cs.double()
        w2cs = self.w2cs.double().cpu()
        cached = self.data_dir / "flow3d_preprocessed" / "cache" / "scene_norm_dict.pth"
        if cached.is_file():
            norm = torch.load(cached, weights_only=False)
            if residual(norm, raw, w2cs) < NORM_TOL:
                return {"scale": float(norm["scale"]), "transfm": norm["transfm"].float(), "source": "cache",
                        "residual": residual(norm, raw, w2cs)}
        norm = solve_norm(raw, w2cs)
        r = residual(norm, raw, w2cs)
        if r > 1e-3:
            raise ValueError(f"{self.path}: no normalisation maps the data's train cameras onto the checkpoint's "
                             f"(residual {r:.1e})")
        return {"scale": float(norm["scale"]), "transfm": norm["transfm"], "source": "solved", "residual": r}

    @functools.cached_property
    def _datasets(self):
        norm = SceneNormDict(scale=self.scene_norm["scale"], transfm=self.scene_norm["transfm"])
        data = replace(self.run.cfg.data, data_dir=str(self.data_dir), load_from_cache=True, scene_norm_dict=norm)
        train, _, val, kpt = get_train_val_datasets(data, load_val=True)
        if train.num_frames != self.num_frames:
            raise ValueError(f"{self.data_dir} has {train.num_frames} train frames, the checkpoint {self.num_frames}")
        return train, val, kpt

    @property
    def wh(self) -> tuple[int, int]:
        H, W = self._datasets[0].imgs.shape[1:3]
        return int(W), int(H)

    def cameras(self, split: str, frames=None) -> list[list[Cam]]:
        frames = range(self.num_frames) if frames is None else [int(t) for t in frames]
        if split == "train":  # the checkpoint's own cameras: the frame it trained in
            return [[Cam(t, "0", self.w2cs[t], self.Ks[t], self.wh)] for t in frames]
        if split != "eval":
            raise ValueError(f"split {split!r}: train or eval")
        val = self._datasets[1]
        by_t: dict[int, list[Cam]] = {}
        if val is not None:
            w2cs, Ks = val.get_w2cs(), val.get_Ks()
            for i, name in enumerate(val.frame_names):
                t = int(val.time_ids[i])
                by_t.setdefault(t, []).append(Cam(t, name, w2cs[i].float().to(self.device),
                                                  Ks[i].float().to(self.device), self.wh))
        return [by_t.get(t, []) for t in frames]

    def shot(self, cam: Cam, mask: str | None = None) -> Shot:
        """`mask`: the protocol's (None), or "valid*covisible" (the Validator's, and the textured mesh's)."""
        train, val, _ = self._datasets
        if cam.cam == "0":  # a train camera; val cameras are named by their frame
            img, valid, fg = train.imgs[cam.t], train.valid_masks[cam.t], train.masks[cam.t]
        else:
            i = val.frame_names.index(cam.cam)
            img, fg = val.imgs[i], val.masks[i]
            covis = getattr(val, "covisible_masks", None)
            covis = torch.ones_like(img[..., 0]) if covis is None else covis[i]
            # evaluate_iphone.py scores the covisible mask alone; the Validator (NVIDIA) valid x covisible
            valid = covis if (mask or self.protocol["mask"]) == "covisible" else val.valid_masks[i] * covis
        dev = self.device
        return Shot(img.to(dev), valid.to(dev).float(), fg.to(dev).float(), {})

    @torch.no_grad()
    def input_depth(self, cam: Cam):
        """SoM's normalised input depth on exactly the domain consumed by its training depth loss."""
        if cam.cam != "0":
            raise ValueError(f"input depth is available only for the train camera, not {cam.cam}")
        train, t = self._datasets[0], cam.t
        depth = train.get_depth(t) if callable(getattr(train, "get_depth", None)) else train.depths[t]
        depth = depth.to(self.device).float()
        if hasattr(train, "valid_masks"):
            masks, valid = train.masks[t], train.valid_masks[t]
        else:  # CasualDataset keeps a lazy tri-state mask instead of stacked tensors.
            tri = train.get_mask(t)
            masks, valid = (tri == 1).float(), (tri != 0).float()
        domain = (valid if self.model.has_bg else masks).to(self.device) > 0.5
        H, W = depth.shape[:2]
        rendered = self.model.render(t, self.w2cs[t:t + 1], self.Ks[t:t + 1], (W, H), return_depth=True)
        if rendered.get("depth_valid") is not None:
            domain &= rendered["depth_valid"][0, ..., 0] > 0.5
        return depth * domain

    # --- rendering ---------------------------------------------------------------------------------------------
    @torch.no_grad()
    def render(self, cam: Cam, renderer: str = "own", need_depth: bool = True) -> dict:
        if renderer != "own":
            raise ValueError(f"SoM runs have one renderer, 'own', not {renderer!r}")
        out = self.model.render(cam.t, cam.w2c[None], cam.K[None], cam.wh, return_depth=True)
        res = {"img": out["img"][0], "depth": out["depth"][0, ..., 0]}
        if "acc" in out:
            res["alpha"] = out["acc"][0, ..., 0]
        return res

    def mesh(self, name: str = "live"):
        """`meshes/<name>.npz`, refused unless saved at this checkpoint's step on this population."""
        binding = load_mesh(self.run, name, self.device)
        got, want = (binding.num_gauss, binding.num_fg), (self.model.num_gaussians, self.model.num_fg_gaussians)
        if got != want:
            raise ValueError(f"meshes/{name}.npz is on (gaussians, fg) {got}, the checkpoint on {want}")
        if binding.frame_verts is not None and binding.frame_verts.shape[0] != self.num_frames:
            raise ValueError(f"meshes/{name}.npz stores {binding.frame_verts.shape[0]} frames, the run has {self.num_frames}")
        return binding

    def photometric(self):
        """SoM's metric classes, one view at a time (`photometric`)."""
        return photometric(self.device)

    # --- tracking ----------------------------------------------------------------------------------------------
    def tracking(self) -> dict | None:
        if self.dataset in MOVIF:
            from som_wrapper import movif

            return movif.gauss_tracking(self)
        if self.dataset != "iphone":
            return None
        return self._keypoints(self.model)

    def mesh_tracking(self, binding, colors=None) -> dict | None:
        """The gaussians' tracking protocol with the posed mesh as the model: each pixel's track is the surface
        point it sees at t (its z-buffered face and barycentrics) on that face posed at each target t. MOVi-F: the GT
        queries (`movif.predict_tracks`)."""
        # the MOVi-F ground-truth exporter: query pixels at G.cam(t_q), through the mesh's tracks_3d
        if self.dataset in MOVIF:
            from som_wrapper import movif

            gt = self.ground_truth()
            return gt.score(movif.predict_tracks(self, gt, model=MeshModel(self.model, binding, colors)))
        if self.dataset != "iphone":
            return None
        return self._keypoints(MeshModel(self.model, binding, colors))

    def _keypoints(self, model) -> dict:
        """SoM's Validator renders the keypoint pairs into a scratch results/keypoints.npz and the unmodified
        evaluate_iphone.py scores them (`keypoint_scores`)."""
        kpt = self._datasets[2]
        if kpt is None:
            return None
        return keypoint_scores(model, kpt, self.data_dir, self.device) | {"by_split": None}

    def ground_truth(self):
        if self.dataset not in MOVIF:
            return None
        from som_wrapper import movif

        return movif.ground_truth(self)


def photometric(device):
    """SoM's metric classes (`flow3d.metrics`, LPIPS-alex) as one function, one view at a time, as evaluate_iphone.py
    calls them: (pred, gt, mask) -> {psnr, ssim, lpips}."""
    from flow3d.metrics import mLPIPS, mPSNR, mSSIM

    psnr, ssim, lpips = mPSNR().to(device), mSSIM().to(device), mLPIPS().to(device)

    def score(pred, gt, mask):
        out = {}
        for key, m, args in (("psnr", psnr, (gt, pred, mask)), ("ssim", ssim, (gt[None], pred[None], mask[None])),
                             ("lpips", lpips, (gt[None], pred[None], mask[None]))):
            m.reset()
            m.update(*args)
            out[key] = float(m.compute())
        return out

    return score


def keypoint_scores(model, kpt, data_dir, device) -> dict:
    """SoM's iPhone keypoint protocol for `model` (the render contract `Validator.validate_keypoints` reads): the
    Validator renders the keypoint pairs of the keypoint dataset `kpt` into a scratch results/keypoints.npz and the
    unmodified evaluate_iphone.py scores them against `data_dir`'s keypoints: {epe, pck_5cm, pck_10cm, aj, avg_pck,
    occ_acc}."""
    from torch.utils.data import DataLoader

    from flow3d.validator import Validator

    data_dir = Path(data_dir)
    with tempfile.TemporaryDirectory(prefix="ds_kpt_") as d:
        with torch.no_grad():
            Validator(model=model, device=device, train_loader=None, val_img_loader=None,
                      val_kpt_loader=DataLoader(kpt, batch_size=1), save_dir=d).validate_keypoints()
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(som.SOM),
                                                                        os.environ.get("PYTHONPATH")]))}
        r = subprocess.run([sys.executable, str(EVALUATE_IPHONE), "--data_dir", str(data_dir),
                            "--result_dir", d, "--seq_names", data_dir.name], env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode:
        raise RuntimeError(f"evaluate_iphone.py failed:\n{r.stdout[-3000:]}")
    means = {k: float(v) for k, v in re.findall(r"^mean (.+?): (\S+)$", r.stdout, re.M)}
    return {key: means.get(name, float("nan")) for name, key in TRACK_KEYS.items()}


def dataset_keypoints(data_dir, make_model, w2c0, device=None) -> dict:
    """SoM's iPhone keypoint protocol in SoM's own normalised world, the data's cached scene normalisation (the same
    for every method): evaluate_iphone.py pads the keypoints a model does not predict with the world origin, so AJ and
    the occlusion accuracy depend on where the origin is. `make_model(transfm, scale)`: the model, given that world
    (x_normalised = (transfm @ [x; 1])[:3] / scale); `w2c0`: the first train camera in the caller's world, checked
    against the keypoint dataset's."""
    from flow3d.data.iphone_dataset import iPhoneDataConfig

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg = iPhoneDataConfig(data_dir=str(data_dir), camera_type="refined", load_from_cache=True)
    train, _, _, kpt = get_train_val_datasets(cfg, load_val=True)  # the keypoint view comes with the val split
    sn = train.scene_norm_dict
    T, sc = sn["transfm"].double(), float(sn["scale"])
    ref = torch.as_tensor(w2c0, dtype=torch.float64) @ torch.linalg.inv(T)
    ref[:3, 3] /= sc
    if float((train.get_w2cs()[0].double() - ref).abs().max()) >= 1e-4:
        raise ValueError(f"{data_dir}: the keypoint dataset's cameras are not the caller's")
    return keypoint_scores(make_model(T, sc), kpt, data_dir, device) | {
        "protocol": "som-iphone keypoints", "frame": "SoM's normalised world (the data's cached scene normalisation)"}


class MeshModel:
    """The part of SoM's `SceneModel` that `Validator.validate_keypoints` reads, with a posed mesh in its place."""

    def __init__(self, model, binding, colors=None):
        self.model, self.binding, self.colors, self.has_bg = model, binding, colors, model.has_bg
        self.near = getattr(model, "mesh_near", raster.NEAR_EPS)

    @functools.lru_cache(maxsize=32)  # noqa: B019  (one instance per call)
    def verts(self, t: int):
        return self.binding.verts_at(self.model, t, self.binding.faces.device)

    def render(self, t, w2cs, Ks, img_wh, target_ts=None, target_w2cs=None, **_):
        attrs = None if target_ts is None else torch.cat(
            [self.verts(s) @ w[:3, :3].T + w[:3, 3] for s, w in zip(target_ts.tolist(), target_w2cs)], 1)
        out = raster.render(self.verts(int(t)), self.binding.faces, w2cs[0], Ks[0], img_wh, antialias=False,
                            need_normal=self.colors is None, attrs=attrs, face_attrs=self.colors, near=self.near)
        img = out["normal"][..., 2:].abs().expand(-1, -1, 3) if self.colors is None else out["face_attrs"]
        r = {"img": img.clamp(0, 1)[None], "depth": out["depth"][None]}
        if attrs is not None:
            r["tracks_3d"] = out["attrs"].reshape(1, img_wh[1], img_wh[0], -1, 3)
        return r
