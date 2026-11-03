# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The paper's evaluation protocol and its datasets in DATASET WORLD: the protocol files (`configs/protocols/paper/`:
the views, the Kubric scene sets and contact events), the scenes' cameras, images and masks, a run's mesh posed in
that world, and the run loader.

DATASET WORLD, where every scored mesh is posed:
  movif     Kubric world: movif-bench v1 scenes/<s>/cams.npz (OpenCV w2c)
  iphone    Shape of Motion's refined COLMAP world: <scene>/flow3d_preprocessed/colmap/sparse (its train 0_* and test
            1_*/2_* frames); not camera/*.json
  nvidia    <scene>/camera/*.json (Shape of Motion's NVIDIA reader: the original cameras)
  panoptic  Dynamic 3D Gaussians' world: <scene>/{train,test}_meta.json w2c

Resolution is the one each dataset's own protocol scores at: iPhone 1x (720x960), NVIDIA 2x, MOVi-F 256x256, Panoptic
640x360. Frame index t = 0..T-1 (the train time ids). K is as the dataset gives it (pixel centres at integer + 0.5);
MOVi-F's non-RGB layers sit +0.25 px off, which only the ground-truth scorer handles (`movif_gt`).

Masks (a "masked" metric scores fg x valid, an unmasked one valid):
  movif     fg = ground-truth instance seg != 0 (the dome and floor are background); valid everywhere
  iphone    fg = track_anything/1x > 0; valid = the RGBA alpha, times the covisible mask on test views
  nvidia    fg = track_anything/2x, any channel > 0; valid = the covisible mask on test views, else everywhere
  panoptic  fg = the train cameras' segs; on the held-out cameras 0/10/15/30, the visual hull of the 27 train segs
            ray-cast into them (`scripts/data/panoptic_masks.py`); valid everywhere
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

#: The protocol files.
PROTOCOL_DIR = Path(__file__).resolve().parents[2] / "configs" / "protocols" / "paper"
PANOPTIC_TEST = (0, 10, 15, 30)  # the held-out cameras
PANOPTIC_TRAIN_VIEW = 1  # the train camera listed as a view
FACTOR = {"iphone": 1, "nvidia": 2}  # the image scale each protocol scores at
#: The held-out foreground masks' default directory inside a Panoptic scene: heldout_fg/<cam>/<t:06d>.png.
HELDOUT_DIR = "heldout_fg"


def load(name: str) -> dict:
    """A protocol file by its stem: `load("kubric56")["scenes"]`, `load("kubric_contact")`, `load("kubric_apart")`."""
    return json.loads((PROTOCOL_DIR / f"{name}.json").read_text())


def protocol_dataset(dataset: str) -> str:
    """The protocol's dataset of a run's: both MOVi-F inputs (`movif`, `movif_gtd`) are Kubric scenes."""
    return "movif" if dataset in ("movif", "movif_gtd") else dataset


# ---------------------------------------------------------------------------------------------------- cameras
@dataclass(frozen=True)
class PCam:
    """A protocol camera, in DATASET WORLD."""

    t: int  # frame index 0..T-1
    cam: str  # camera id: "0" the monocular train camera, "1"/"2"/"3" its test rigs, a Panoptic id
    name: str  # the source frame: SoM "1_00012", Panoptic "10/000012", MOVi-F "00012", a fixed view "fixed0@t"
    w2c: tuple  # 4x4 OpenCV (nested tuples, hashable)
    K: tuple  # 3x3, pixels
    wh: tuple  # (W, H)
    split: str  # "train" | "test" | "virtual"

    @property
    def w2c_np(self):
        return np.array(self.w2c, np.float64)

    @property
    def K_np(self):
        return np.array(self.K, np.float64)

    def to_json(self):
        return {"t": self.t, "cam": self.cam, "name": self.name, "split": self.split,
                "w2c": [list(r) for r in self.w2c], "K": [list(r) for r in self.K], "wh": list(self.wh)}


def _tup(a):
    return tuple(tuple(float(x) for x in r) for r in np.asarray(a, np.float64))


def views(dataset: str, scene: str) -> dict:
    """The scene's views file: {format, dataset, scene, T, showcase, views: {name: [camera record, ...]}}."""
    return json.loads((PROTOCOL_DIR / "views" / protocol_dataset(dataset) / f"{scene}.json").read_text())


def cam_of(rec: dict) -> PCam:
    return PCam(rec["t"], rec["cam"], rec["name"], _tup(rec["w2c"]), _tup(rec["K"]), tuple(rec["wh"]), rec["split"])


def view_cams(dataset: str, scene: str, view: str) -> list[PCam]:
    return [cam_of(r) for r in views(dataset, scene)["views"][view]]


def scored(dataset: str, cams: list[PCam], view: str) -> bool:
    """Whether a view is scored: it holds held-out cameras (MOVi-F, which has none: its train view)."""
    return any(c.split == "test" for c in cams) or (protocol_dataset(dataset) == "movif" and view == "train")


# ---------------------------------------------------------------------------------------------------- images
def _read(path: Path) -> np.ndarray:
    import imageio.v2 as imageio

    return np.asarray(imageio.imread(path))


def _rgb(path: Path) -> np.ndarray:
    """(H, W, 3) uint8: an RGBA image without its alpha, a grey one replicated."""
    a = _read(path)
    if a.ndim == 2:
        return np.repeat(a[..., None], 3, -1)
    if a.shape[-1] == 2:  # grey + alpha
        return np.repeat(a[..., :1], 3, -1)
    return np.ascontiguousarray(a[..., :3])


# ---------------------------------------------------------------------------------------------------- COLMAP
def _read_colmap(sparse: Path):
    """{name: (w2c 4x4, K 3x3)} of a COLMAP binary model (the focal length and principal point only, as SoM's
    get_colmap_camera_params)."""
    cams = {}
    with open(sparse / "cameras.bin", "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        nparams = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}
        for _ in range(n):
            cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
            p = struct.unpack("<" + "d" * nparams[model], f.read(8 * nparams[model]))
            if model in (0, 2, 3):  # SIMPLE_PINHOLE, SIMPLE_RADIAL, RADIAL: f, cx, cy
                fx = fy = p[0]
                cx, cy = p[1], p[2]
            else:  # PINHOLE, OPENCV, ...: fx, fy, cx, cy
                fx, fy, cx, cy = p[:4]
            cams[cid] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)
    out = {}
    with open(sparse / "images.bin", "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            iid, qw, qx, qy, qz, tx, ty, tz, cid = struct.unpack("<idddddddi", f.read(64))
            name = b""
            while (c := f.read(1)) != b"\x00":
                name += c
            npts = struct.unpack("<Q", f.read(8))[0]
            f.seek(24 * npts, 1)
            q = np.array([qw, qx, qy, qz])
            q /= np.linalg.norm(q)
            w, x, y, z = q
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                          [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                          [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
            w2c = np.eye(4)
            w2c[:3, :3], w2c[:3, 3] = R, [tx, ty, tz]
            out[name.decode()] = (w2c, cams[cid])
    return out


def _dycheck_cam(path: Path, factor: int):
    c = json.loads(path.read_text())
    R, pos = np.array(c["orientation"], np.float64), np.array(c["position"], np.float64)
    w2c = np.eye(4)
    w2c[:3, :3], w2c[:3, 3] = R, -R @ pos
    f, (cx, cy) = c["focal_length"], c["principal_point"]
    K = np.array([[f, 0, cx], [0, f * c.get("pixel_aspect_ratio", 1.0), cy], [0, 0, 1]], np.float64)
    K[:2] /= factor
    return w2c, K


# ---------------------------------------------------------------------------------------------------- scenes
@dataclass
class Scene:
    dataset: str
    scene: str
    T: int
    train: list  # [PCam], every train camera of every frame
    test: list  # [PCam], the held-out cameras ([] on MOVi-F)
    views: dict  # name -> [PCam] (one camera per listed frame)
    showcase: str  # the view used for figures
    root: Path
    gt_dir: Path | None = None  # MOVi-F: the ground truth (gt/<scene>)
    heldout: Path | None = None  # Panoptic: the held-out foreground masks, <heldout>/<cam>/<t:06d>.png
    extra: dict = field(default_factory=dict)

    def _real(self, cam: PCam) -> PCam:
        """A fixed view's camera at its own frame (`fixed0@t0`, split train) is that frame's train camera."""
        if "@" in cam.name and cam.split != "virtual":
            return next(c for c in self.train if c.t == cam.t)
        return cam

    def image(self, cam: PCam) -> np.ndarray:
        """(H, W, 3) uint8 ground-truth image."""
        return _rgb(self._img_path(self._real(cam)))

    def has_image(self, cam: PCam) -> bool:
        cam = self._real(cam)
        return cam.split != "virtual" and self._img_path(cam).is_file()

    def fg(self, cam: PCam) -> np.ndarray | None:
        """(H, W) bool foreground mask, None where the protocol has none."""
        cam = self._real(cam)
        p = self._mask_path(cam)
        if p is None or not p.is_file():
            return None
        if self.dataset == "movif":
            return self._movif_layer("seg")[cam.t] != 0
        m = _read(p)
        if m.ndim == 3:
            m = m[..., :3].sum(-1)
        return m > 0

    def valid(self, cam: PCam) -> np.ndarray | None:
        """(H, W) bool: the protocol's scoring mask besides fg (iPhone: the RGBA alpha, times the covisible mask on
        test frames; NVIDIA test: the covisible mask). None = every pixel."""
        cam = self._real(cam)
        if self.dataset == "iphone" and cam.split in ("train", "test"):
            a = _read(self._img_path(cam))
            v = a[..., 3] > 127 if a.ndim == 3 and a.shape[-1] == 4 else np.ones(a.shape[:2], bool)
            if cam.split == "test":
                v &= _read(self.root / "flow3d_preprocessed/covisible/1x/val" / f"{cam.name}.png") > 127
            return v
        if self.dataset == "nvidia" and cam.split == "test":
            p = self.root / "flow3d_preprocessed/covisible/2x/val" / f"{cam.name}.png"
            return _read(p) > 127 if p.is_file() else None
        return None

    def depth_prior(self, cam: PCam) -> np.ndarray | None:
        """(H, W) float32 z-depth in DATASET WORLD units from the dataset or the input (never a method), 0 = none:
        MOVi-F the ground-truth z; iPhone SoM's Depth Anything aligned to the refined COLMAP world (1 / disparity);
        NVIDIA depth/2x (SoM's prior). Panoptic: None."""
        cam = self._real(cam)
        if cam.split == "virtual":
            return None
        if self.dataset == "movif":
            return self._movif_layer("depth_z")[cam.t].astype(np.float32)
        if self.dataset == "iphone" and cam.split == "train":
            d = np.load(self.root / "flow3d_preprocessed/aligned_depth_anything_colmap/1x" / f"{cam.name}.npy")
            d = np.asarray(d, np.float32).squeeze()
            return np.where(d > 1e-3, 1.0 / np.maximum(d, 1e-3), 0.0).astype(np.float32)
        if self.dataset == "nvidia" and cam.split == "train":
            d = np.asarray(np.load(self.root / "depth/2x" / f"{cam.name}.npy"), np.float32).squeeze()
            return np.where(d > 1e-3, d, 0.0)
        return None

    def _img_path(self, cam: PCam) -> Path:
        if self.dataset == "movif":
            return self.root / "rgb" / f"{cam.t:05d}.png"
        if self.dataset in FACTOR:
            return self.root / f"rgb/{FACTOR[self.dataset]}x" / f"{cam.name}.png"
        cid, t = cam.name.split("/")
        return self.root / "ims" / cid / f"{t}.jpg"

    def _mask_path(self, cam: PCam) -> Path | None:
        if cam.split == "virtual":
            return None
        if self.dataset == "movif":
            return self.root / "scene.npz"
        if self.dataset in FACTOR:
            return self.root / f"flow3d_preprocessed/track_anything/{FACTOR[self.dataset]}x" / f"{cam.name}.png"
        cid, t = cam.name.split("/")
        if int(cid) in PANOPTIC_TEST:
            return (self.heldout or self.root / HELDOUT_DIR) / cid / f"{t}.png"
        return self.root / "seg" / cid / f"{t}.png"

    def _movif_layer(self, key):
        cache = self.extra.setdefault("_layers", {})
        if key not in cache:
            if key == "depth_z":
                cache[key] = np.load(self.root / "depth_z.npy")
            else:
                with np.load(self.root / "scene.npz") as s:
                    cache[key] = s[key]
        return cache[key]


def _fixed(cams: list, T: int, name="fixed0") -> list:
    """The first camera held fixed over every frame (a virtual view: no ground truth but at its own frame)."""
    c = cams[0]
    return [PCam(t, name, f"{name}@{t}", c.w2c, c.K, c.wh, "virtual" if t != c.t else c.split) for t in range(T)]


def _som(dataset: str, scene: str, root: Path) -> Scene:
    factor = FACTOR[dataset]
    tr = json.loads((root / "splits/train.json").read_text())
    va = json.loads((root / "splits/val.json").read_text())
    T = len(tr["frame_names"])
    if tr["time_ids"] != list(range(T)):
        raise ValueError(f"{root}: train time ids are not 0..T-1")
    names = tr["frame_names"] + va["frame_names"]
    if dataset == "iphone":
        colmap = _read_colmap(root / "flow3d_preprocessed/colmap/sparse")
        get = lambda n: colmap[n + ".png"]  # noqa: E731
    else:
        get = lambda n: _dycheck_cam(root / "camera" / f"{n}.json", factor)  # noqa: E731
    H, W = _read(root / f"rgb/{factor}x" / f"{names[0]}.png").shape[:2]
    cams = {}
    for n in names:
        w2c, K = get(n)
        cams[n] = (_tup(w2c), _tup(K))
    train = [PCam(t, "0", n, *cams[n], (W, H), "train") for t, n in zip(tr["time_ids"], tr["frame_names"])]
    test = [PCam(int(t), str(c), n, *cams[n], (W, H), "test")
            for t, c, n in zip(va["time_ids"], va["camera_ids"], va["frame_names"])]
    views_ = {"train": train}
    for c in sorted({x.cam for x in test}, key=int):
        views_[f"test{c}"] = sorted((x for x in test if x.cam == c), key=lambda x: x.t)
    static = all(np.allclose(x.w2c, train[0].w2c, atol=1e-9) for x in train)
    showcase = "train"
    if not static:
        views_["fixed0"] = _fixed(train, T)
        showcase = "fixed0"
    return Scene(dataset, scene, T, train, test, views_, showcase, root,
                 extra={"factor": factor, "static_train_cam": static})


def _movif(scene: str, root: Path, gt_dir: Path | None) -> Scene:
    with np.load(root / "cams.npz") as c:
        K, w2c = c["K"], c["w2c"]
    T = len(w2c)
    W = H = 256
    train = [PCam(t, "0", f"{t:05d}", _tup(w2c[t]), _tup(K), (W, H), "train") for t in range(T)]
    return Scene("movif", scene, T, train, [], {"train": train, "fixed0": _fixed(train, T)}, "fixed0", root,
                 gt_dir=gt_dir)


def _panoptic(scene: str, root: Path, heldout: Path | None) -> Scene:
    train, test = [], []
    for split, out in (("train", train), ("test", test)):
        m = json.loads((root / f"{split}_meta.json").read_text())
        W, H = int(m["w"]), int(m["h"])
        for t in range(len(m["fn"])):
            for i, cid in enumerate(m["cam_id"][t]):
                fn = m["fn"][t][i]
                if fn != f"{cid}/{t:06d}.jpg":
                    raise ValueError(f"{root}/{split}_meta.json: frame {t} camera {cid} is {fn}")
                out.append(PCam(t, str(cid), f"{cid}/{t:06d}", _tup(m["w2c"][t][i]), _tup(m["k"][t][i]), (W, H),
                                split))
    T = 1 + max(c.t for c in train)
    views_ = {f"cam{c:02d}": [x for x in test if x.cam == str(c)] for c in PANOPTIC_TEST}
    views_[f"cam{PANOPTIC_TRAIN_VIEW:02d}"] = [x for x in train if x.cam == str(PANOPTIC_TRAIN_VIEW)]
    return Scene("panoptic", scene, T, train, test, views_, "cam00", root, heldout=heldout)


def scene(dataset: str, name: str, root, gt_dir=None, heldout_masks=None) -> Scene:
    """The scene `name` of `dataset` from its data directory `root` (MOVi-F: movif-bench v1's scenes/<name>, with
    `gt_dir` its gt/<name>). `heldout_masks`: a directory of <scene>/<cam>/<t:06d>.png held-out Panoptic masks
    (default the scene's own heldout_fg/)."""
    root, dataset = Path(root), protocol_dataset(dataset)
    if dataset in FACTOR:
        return _som(dataset, name, root)
    if dataset == "movif":
        return _movif(name, root, None if gt_dir is None else Path(gt_dir))
    if dataset == "panoptic":
        return _panoptic(name, root, None if heldout_masks is None else Path(heldout_masks) / name)
    raise ValueError(f"dataset {dataset!r}: the protocol covers movif, iphone, nvidia and panoptic")


def data_root(view) -> tuple[Path, Path | None]:
    """(root, gt_dir) of a run's scene for `scene`: the run's data directory; MOVi-F the movif-bench scene and ground
    truth its layout's movif.json names."""
    d = Path(view.data_dir)
    if protocol_dataset(view.dataset) == "movif":
        marker = json.loads((d / "movif.json").read_text())
        return Path(marker["scene_dir"]), Path(marker["gt_dir"])
    return d, None


def movif_gt(S: Scene, wrapper):
    """The MOVi-F ground truth of `S` in DATASET WORLD (the Kubric world, scale 1), `som_wrapper.movif.MovifGT`
    through the upstream registry `wrapper`: depth, normal and seg maps on its pixel grid (`cam(t)`), the tracks."""
    from dynamic_shells.post.view import Cam

    cams = []
    for c in S.train:
        w2c, K = tensors(c)
        cams.append(Cam(c.t, "0", w2c, K, c.wh))
    return wrapper("som").movif_ground_truth(S.root, S.gt_dir, cams)


def tensors(cam: PCam, device=None):
    """(w2c, K) float32 tensors of a protocol camera."""
    device = device or default_device()
    return (torch.tensor(cam.w2c_np, dtype=torch.float32, device=device),
            torch.tensor(cam.K_np, dtype=torch.float32, device=device))


def default_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------------------------------- a run
def open_run(run, wrapper, **kw):
    """The run's `RunView` through the upstream registry `wrapper` (`scripts/_upstreams.py`), by its cfg.yaml."""
    from dynamic_shells.core.runmeta import read_meta

    if wrapper is None:
        raise ValueError("loading a run needs the upstream registry: run this through `python -m scripts.evaluate`")
    return wrapper(read_meta(run)["upstream"]).view(run, **kw)


def run_to_dataset(view) -> tuple[np.ndarray, np.ndarray]:
    """(N, N^-1), 4x4 float64, with x_dataset_h = N @ x_run_h: SoM runs live in their scene normalisation, x_run =
    (transfm @ [x; 1])[:3] / scale, so N = inv(transfm) @ diag(scale, scale, scale, 1); D3DGS runs in the dataset's
    world (identity)."""
    if view.upstream == "d3dgs":
        return np.eye(4), np.eye(4)
    norm = view.scene_norm
    s, T = float(norm["scale"]), np.asarray(torch.as_tensor(norm["transfm"]).double().cpu())
    N = np.linalg.inv(T) @ np.diag([s, s, s, 1.0])
    return N, np.linalg.inv(N)


def w2c_in_run(view, w2c_dataset: np.ndarray) -> np.ndarray:
    """A DATASET WORLD camera in the run's world (rigid: SoM's normalize_w2c)."""
    if view.upstream == "d3dgs":
        return w2c_dataset
    norm = view.scene_norm
    n = w2c_dataset @ np.linalg.inv(np.asarray(torch.as_tensor(norm["transfm"]).double().cpu()))
    n[:3, 3] /= float(norm["scale"])
    return n


class DatasetMesh:
    """A run's mesh `name` posed at every frame, in DATASET WORLD: the view's posing (`MeshBinding.verts_at`: D3DGS
    poses the background at frame 0 by default; a mesh storing its vertices per frame is read as stored), then
    `run_to_dataset`. One connectivity for every frame. Each frame is posed once and kept on the CPU."""

    def __init__(self, view, name: str = "live", device=None):
        self.view, self.name = view, name
        self.device = torch.device(device) if device is not None else default_device()
        self.binding = view.mesh(name)
        self.T = int(view.num_frames)
        fv = getattr(self.binding, "frame_verts", None)
        if fv is not None and fv.shape[0] != self.T:
            raise ValueError(f"meshes/{name}.npz stores {fv.shape[0]} frames, the run has {self.T}")
        self.stored = fv is not None
        self.N = torch.tensor(run_to_dataset(view)[0], dtype=torch.float32, device=self.device)
        self.faces = self.binding.faces.to(self.device).long()
        vc = self.binding.vert_cluster
        self.face_label = None if vc is None else vc.to(self.device)[self.faces[:, 0]].long()
        self._cache: dict[int, torch.Tensor] = {}

    @property
    def num_verts(self) -> int:
        return int(self.binding.num_verts)

    @property
    def num_faces(self) -> int:
        return int(self.faces.shape[0])

    @torch.no_grad()
    def verts(self, t: int) -> torch.Tensor:
        """(V, 3) float32 on the device, a copy (the cache stays as posed)."""
        t = int(t)
        if t not in self._cache:
            v = self.binding.verts_at(self.view.model, t, self.device)
            self._cache[t] = (v @ self.N[:3, :3].T + self.N[:3, 3]).float().cpu()
        return self._cache[t].to(self.device, copy=True)

    def posing(self) -> str:
        """How the vertices were posed, for the json."""
        if self.stored:
            return "stored per frame"
        return f"bg_pose {self.view.bg_pose}" if getattr(self.view, "bg_pose", None) else "the run's posing"
