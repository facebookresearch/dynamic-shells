# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""D3DGS's run view (`dynamic_shells/post/view.py`): a run's `params.npz` on its Panoptic scene. Train
cameras are every camera of `train_meta.json` at each frame (fg from their segs), eval cameras the held-out
cameras 0/10/15/30 of `test_meta.json` (no seg); both renderers: "theirs" (their rasterizer through their
`setup_camera`, the stock protocol) and "own" (the renderer the run trained with: `ours.rasterize` with its scale
floor, mip filter and knobs, else theirs); their `calc_psnr` / `calc_ssim` and LPIPS-VGG on [0, 1].

    from d3dgs_wrapper import view; v = view.load(RUN)

`--gauss-near-frac 0` (no near culling of the Gaussians) gives the stock protocol exactly: frame-0 opacities and
scales, black background, near 1.0, far 100, the meta's float64 intrinsics into `setup_camera`, images to float on the
GPU then over 255, render and GT clamped to [0, 1], seed 0 and deterministic algorithms. By default, Gaussians whose
camera-space centre lies nearer than the mesh protocol's near plane are dropped before either renderer.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before torch initialises cuBLAS

import numpy as np  # noqa: E402
import roma  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402

from d3dgs_wrapper.data import HELD_OUT  # noqa: E402
from d3dgs_wrapper.scene import MESH_NEAR, NEAR  # noqa: E402
from dynamic_shells.core.modules import MIN_SCALE  # noqa: E402
from dynamic_shells.milo.binding import MeshBinding  # noqa: E402
from dynamic_shells.post.view import Cam, Shot  # noqa: E402
from dynamic_shells.rendering import ours  # noqa: E402
from dynamic_shells.rendering.mip import mip_apply  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LPIPS_PKG = ROOT / "third_party" / "gaussian-wrapping" / "gaussian_wrapping" / "lpipsPyTorch"
FAR = 100.0
REQUIRED = ("means3D", "rgb_colors", "unnorm_rotations", "logit_opacities", "log_scales")


#: Where a mesh's background pivots are posed at frame t (`--bg-pose`): "frame0", the refined frame 0 its meshes
#: were built on (their bg term holds every later frame's background at the tracker's frame 0, so per frame it steps
#: at frame 1), or "per-frame", each frame's own params.
BG_POSES = ("frame0", "per-frame")


def load(run, step: str = "last", device=None, data_dir=None, bg_pose: str = "frame0") -> "D3dgsView":
    return D3dgsView(Path(run), device, data_dir, bg_pose)


def section(cfg: dict, name: str) -> dict:
    out = cfg
    for key in name.split("."):
        out = out.get(key, {}) if isinstance(out, dict) else {}
    return out if isinstance(out, dict) else {}


def trained_with_ours(cfg: dict) -> bool:
    return bool(section(cfg, "rendering.ours").get("on", False))


def lpips_package():
    """`third_party/gaussian-wrapping`'s lpipsPyTorch, loaded by path as `lpipsPyTorch` (its directory on the path
    would also expose Gaussian Wrapping's generic top-level names); byte-identical to the stock evaluate.py's."""
    if "lpipsPyTorch" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "lpipsPyTorch", LPIPS_PKG / "__init__.py", submodule_search_locations=[str(LPIPS_PKG)])
        package = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = package
        spec.loader.exec_module(package)
    return sys.modules["lpipsPyTorch"]


def data_dir_of(cfg: dict, meta: dict) -> Path:
    d = Path(cfg["data_dir"])
    if (d / "train_meta.json").is_file():
        return d
    try:
        from dynamic_shells.plugin.recipe import scene_dir

        listed = Path(scene_dir(meta.get("dataset", "panoptic"), meta.get("scene", d.name)))
    except Exception:  # noqa: BLE001
        return d
    return listed if (listed / "train_meta.json").is_file() else d


class ParamsScene:
    """A params.npz as the milo code reads a scene: posed per frame (frame 0 canonical), fg first by `seg_colors`
    (the refine's storage), the run's scale floor and mip filter, rendering.ours' knobs, its learned normals and
    the D3DGS mesh cull (`mesh_near`)."""

    mesh_near = MESH_NEAR

    def __init__(self, p: dict, arrays: dict, cfg: dict, device):
        self.means, self.colors = p["means3D"], p["rgb_colors"]  # (T, G, 3)
        self.unnorm = p["unnorm_rotations"]
        floor = MIN_SCALE if section(cfg, "core.robust").get("on") else 0.0
        mip = torch.tensor(arrays["mip_filter"], device=device).float() if "mip_filter" in arrays else None
        self.scales, self.opacities = mip_apply(torch.exp(p["log_scales"]).clamp_min(floor),
                                                torch.sigmoid(p["logit_opacities"])[:, 0], mip)
        knobs = {k: float(v) for k, v in section(cfg, "rendering.ours").items()
                 if k in ("tau", "kernel_size")}
        self.backend = SimpleNamespace(cfg=SimpleNamespace(**knobs)) if trained_with_ours(cfg) else None
        n = arrays.get("normals")  # (G, 4): direction, confidence (`normal_field.decode_normals`)
        n = None if n is None else torch.tensor(n, device=device).float()
        self.normals = None if n is None else F.normalize(n[:, :3], dim=-1) * torch.tanh(n[:, 3:4])
        self.num_frames, self.num_gaussians = self.means.shape[:2]
        seg = arrays.get("seg_colors")
        fg = np.ones(self.num_gaussians, bool) if seg is None else seg[:, 0] > 0.5
        nfg = int(fg.sum())
        #: fg rows first (the refine's storage, the tracker's once modules join): what a mesh's bindings index;
        #: a stock tracker interleaves them, which scores but cannot host a mesh
        self.fg_first = bool(fg[:nfg].all())
        self.num_fg_gaussians = nfg
        self.has_bg = nfg < self.num_gaussians
        #: `core.poses.mesh_pose_at` poses these rows at frame 0 while `bg_frame0` (the view's `bg_pose`); the
        #: gaussians themselves (`compute_poses_all`, the renders) stay per frame, as trained
        self.bg_rows = torch.from_numpy(~fg).to(self.means.device)
        self.bg_frame0 = True

    @property
    def has_normals(self) -> bool:
        return self.normals is not None

    def compute_poses_all(self, ts):
        idx = [0] if ts is None else [int(t) for t in ts.tolist()]
        return self.means[idx].transpose(0, 1), F.normalize(self.unnorm[idx], dim=-1).transpose(0, 1)

    def get_scales_all(self):
        return self.scales

    def get_opacities_all(self):
        return self.opacities[:, None]

    def get_colors_all(self):
        return self.colors[0]

    def get_normals_all(self, quats, w2c=None):
        """(G, 4) posed quats -> (G, 3) learned normals in world space, or view space given `w2c`."""
        n = self.normals
        if n is None:  # no learned field: each gaussian's shortest axis
            n = F.one_hot(self.scales.argmin(1), 3).float()
        n = torch.einsum("gij,gj->gi", roma.unitquat_to_rotmat(roma.quat_wxyz_to_xyzw(quats)), n)
        return (n if w2c is None else n @ w2c[:3, :3].T).contiguous()


class D3dgsView:
    upstream = "d3dgs"

    def __init__(self, path: Path, device=None, data_dir=None, bg_pose: str = "frame0"):
        if bg_pose not in BG_POSES:
            raise ValueError(f"bg_pose {bg_pose!r}: one of {BG_POSES}")
        if not torch.cuda.is_available():
            raise RuntimeError("the D3DGS view renders with their CUDA rasterizer")
        self.bg_pose = bg_pose
        self.device = torch.device(device or "cuda")
        self.path = Path(path)
        cfg = self.path / "cfg.yaml"
        self.cfg = (yaml.safe_load(cfg.read_text()) or {}) if cfg.is_file() else {}
        if data_dir:
            self.cfg.setdefault("data_dir", str(data_dir))
        meta = {"dataset": "panoptic", "scene": Path(self.cfg["data_dir"]).name}
        if cfg.is_file():
            try:
                from dynamic_shells.core.runmeta import read_meta

                meta = read_meta(self.path)
            except ImportError:  # no runmeta: the defaults above
                pass
            # Recorded settings that are not current options are dropped (`drop_retired`); a run whose recorded
            # behaviour the current code does not reproduce is refused here.
            from dynamic_shells.plugin import config as plugin_config, module

            host = {"init": "d3dgs.track", "fit": "d3dgs.refine"}.get(meta.get("stage"))
            self.cfg = plugin_config.drop_retired(self.cfg, module.discover(), host, str(self.path))
        self.dataset = meta.get("dataset") or "panoptic"
        self.scene = meta.get("scene") or Path(self.cfg["data_dir"]).name
        self.data_dir = Path(data_dir) if data_dir else data_dir_of(self.cfg, meta)
        self.train_meta, self.test_meta = (json.loads((self.data_dir / f"{s}_meta.json").read_text())
                                           for s in ("train", "test"))
        with np.load(self.path / "params.npz") as z:
            arrays = {k: z[k] for k in z.files}
        missing = [k for k in REQUIRED if k not in arrays]
        if missing:
            raise ValueError(f"{self.path}/params.npz lacks {missing}")
        T_, G = arrays["means3D"].shape[:2]
        for k, shape in {"means3D": (T_, G, 3), "rgb_colors": (T_, G, 3), "unnorm_rotations": (T_, G, 4),
                         "logit_opacities": (G, 1), "log_scales": (G, 3)}.items():
            if tuple(arrays[k].shape) != shape:
                raise ValueError(f"params.npz array {k} has shape {tuple(arrays[k].shape)}, expected {shape}")
        # their evaluate.py's conversion, so the stock protocol gives their exact values
        self.params = {k: torch.tensor(v).cuda().float() for k, v in arrays.items() if k in REQUIRED}
        self.model = ParamsScene(self.params, arrays, self.cfg, self.device)
        self.model.bg_frame0 = bg_pose == "frame0"
        self.num_frames = int(self.params["means3D"].shape[0])
        if len(self.train_meta["fn"]) < self.num_frames or len(self.test_meta["fn"]) < self.num_frames:
            raise ValueError("dataset metadata has fewer frames than params.npz")
        self.wh = (int(self.test_meta["w"]), int(self.test_meta["h"]))
        self.active = frozenset(_active(self.cfg))
        live = self.path / "meshes" / "live.npz"
        self.step = int((MeshBinding.load(str(live)).meta or {}).get("step", 0)) if live.is_file() else 0
        ours_on = trained_with_ours(self.cfg)
        self.protocol = {"name": "d3dgs-heldout", "split": "test", "mask": "full", "lpips_net": "vgg-0.1",
                         "renderers": ["theirs", "own"] if ours_on else ["theirs"],
                         "headline": "own" if ours_on else "theirs", "deterministic": True, "quantize": False,
                         "matmul_precision": "highest"}
        self._raw: dict[tuple[int, str], tuple[list, list]] = {}

    # --- frames, poses, cameras -------------------------------------------------------------------------------
    def poses(self, t):
        m, q = self.model.compute_poses_all(None if t is None else torch.tensor([int(t)]))
        return m[:, 0], q[:, 0]

    def cameras(self, split: str, frames=None, cams=None) -> list[list[Cam]]:
        """`split` "train": every training camera of each frame; "eval": the held-out cameras 0, 10, 15, 30 in that
        order (`cams`: those ids only)."""
        md = {"train": self.train_meta, "eval": self.test_meta}[split]
        frames = range(self.num_frames) if frames is None else [int(t) for t in frames]
        ids = HELD_OUT if split == "eval" else None
        if split == "eval":
            overlap = sorted(set(map(int, self.train_meta["cam_id"][0])) & set(HELD_OUT))
            if overlap:
                raise ValueError(f"training and held-out cameras overlap: {overlap}")
        out, f32 = [], dict(device=self.device, dtype=torch.float32)
        for t in frames:
            row = [int(c) for c in md["cam_id"][t]]
            order = [row.index(c) for c in ids] if ids is not None else range(len(row))
            frame = []
            for i in order:
                cid = row[i]
                if cams is not None and cid not in cams:
                    continue
                self._raw[(t, str(cid))] = (md["k"][t][i], md["w2c"][t][i], md["fn"][t][i], split)
                frame.append(Cam(t, str(cid), torch.tensor(md["w2c"][t][i], **f32), torch.tensor(md["k"][t][i], **f32),
                                 (int(md["w"]), int(md["h"]))))
            out.append(frame)
        return out

    def shot(self, cam: Cam, mask: str | None = None) -> Shot:  # every pixel valid, whatever `mask` asks
        from PIL import Image

        _, _, fn, split = self._raw[(cam.t, cam.cam)]
        img = torch.tensor(np.array(Image.open(self.data_dir / "ims" / fn))).float().cuda() / 255
        fg = None
        if split == "train":
            seg = np.array(Image.open(self.data_dir / "seg" / fn.replace(".jpg", ".png")))
            fg = torch.from_numpy(seg).to(self.device).float()
        return Shot(img, torch.ones(img.shape[:2], device=self.device), fg, {})

    # --- rendering ---------------------------------------------------------------------------------------------
    @functools.cached_property
    def _theirs(self):
        from d3dgs_wrapper import upstream

        T = upstream.load()
        opacities, scales = torch.sigmoid(self.params["logit_opacities"]), torch.exp(self.params["log_scales"])
        return T, opacities, scales

    @torch.no_grad()
    def render(self, cam: Cam, renderer: str = "own", need_depth: bool = True, near: float | None = None) -> dict:
        if renderer == "own" and self.model.backend is None:
            renderer = "theirs"  # a stock run trained with their rasterizer
        p, t = self.params, cam.t
        means = p["means3D"][t]
        keep = slice(None)
        if near is not None:
            keep = (means @ cam.w2c[2, :3] + cam.w2c[2, 3]) > near
        if renderer == "theirs":
            T, opacities, scales = self._theirs
            raw = self._raw.get((cam.t, cam.cam))  # the meta's float64 values, as their evaluate.py passes them
            k, w2c = raw[:2] if raw is not None else (cam.K.tolist(), cam.w2c.tolist())  # a novel camera
            rendervar = {"means3D": means[keep], "colors_precomp": p["rgb_colors"][t][keep],
                         "rotations": F.normalize(p["unnorm_rotations"][t][keep]), "opacities": opacities[keep],
                         "scales": scales[keep], "means2D": torch.zeros_like(means[keep])}
            setting = T.setup_camera(cam.wh[0], cam.wh[1], k, w2c, near=NEAR, far=FAR)
            img, _, depth = T.Renderer(raster_settings=setting)(**rendervar)
            return {"img": img.permute(1, 2, 0), "depth": None if depth is None else depth[0]}
        if renderer != "own":
            raise ValueError(f"renderer {renderer!r}: own or theirs")
        m = self.model
        out = ours.rasterize(means[keep], F.normalize(p["unnorm_rotations"][t][keep]), m.scales[keep],
                             m.opacities[keep], p["rgb_colors"][t][keep], cam.w2c, cam.K, cam.wh,
                             m.scales.new_zeros(3), **ours.knobs(m), require_depth=need_depth, znear=NEAR)
        res = {"img": out["img"], "alpha": out.get("alpha")}
        if need_depth:
            res["depth"] = out["depth"][..., 0]
        return res

    def mesh(self, name: str = "live"):
        """`meshes/<name>.npz`, checked against params.npz's rows (a finished refine may keep no checkpoint to
        name a step)."""
        if not self.model.fg_first:
            raise ValueError("params.npz interleaves fg and bg (a stock tracker's layout), which no mesh indexes")
        binding = MeshBinding.load(str(self.path / "meshes" / f"{name}.npz"), device=self.device)
        if binding.num_gauss != self.model.num_gaussians:
            raise ValueError(f"meshes/{name}.npz is bound to {binding.num_gauss} gaussians, params.npz has "
                             f"{self.model.num_gaussians}")
        if binding.frame_verts is not None and binding.frame_verts.shape[0] != self.num_frames:
            raise ValueError(f"meshes/{name}.npz stores {binding.frame_verts.shape[0]} frames, the run has {self.num_frames}")
        return binding

    def photometric(self):
        """Their `calc_psnr` / `calc_ssim` and LPIPS("vgg", "0.1") on the full frame, as their evaluate.py: render
        (made contiguous channels-first) and GT (channels-first, as loaded) clamped to [0, 1]; `mask` unused."""
        T = self._theirs[0]
        lpips = lpips_package().LPIPS("vgg", "0.1").cuda().eval()

        def score(pred, gt, mask=None):
            rendered, target = pred.permute(2, 0, 1), gt.permute(2, 0, 1)
            if not rendered.is_contiguous():
                rendered = rendered.contiguous()
            if not torch.isfinite(rendered).all() or not torch.isfinite(target).all():
                raise ValueError("non-finite RGB")
            batch = rendered.clamp(0, 1).unsqueeze(0), target.clamp(0, 1).unsqueeze(0)
            return {"psnr": float(T.calc_psnr(*batch).item()), "ssim": float(T.calc_ssim(*batch).item()),
                    "lpips": float(lpips(*batch).item())}

        return score

    def tracking(self):
        return None

    def mesh_tracking(self, binding, colors=None):
        return None

    def ground_truth(self):
        return None


def _active(cfg: dict) -> list[str]:
    from dynamic_shells.plugin import module

    out = []
    for m in module.discover():
        sec = section(cfg, m.name)
        if m.Cfg is not None and sec:
            try:
                if m.enabled(m.Cfg(**{k: v for k, v in sec.items() if k in m.Cfg.__dataclass_fields__})):
                    out.append(m.name)
            except Exception:  # noqa: BLE001  (a section its Cfg does not accept)
                continue
    return out
