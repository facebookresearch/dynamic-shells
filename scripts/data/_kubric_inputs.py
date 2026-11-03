# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The training inputs of one converted MOVi-F scene (`docs/data/kubric.md`), both computed with Shape of Motion's
own preprocessing (third_party/shape-of-motion/preproc), called, not copied.

depth_da1: Depth Anything v1-large disparity as SoM's compute_depth.get_depth_anything_disp(ret_type="uint16")
computes it (the HF depth-estimation pipeline, which already returns the bicubic resize to the image size, then
to_uint16's min-max quantisation, read back / 65535); under transformers 4.46.3 that function's own interpolate fails on
the pipeline's 2D output, so its body is inlined here. Then per frame disp = a * da + b, fitted by least squares to the
GT disparity 1/z over every pixel; stored as (24, H, W) float32 disparity, unclamped.

tracks2d_bootstapir: SoM's compute_tracks_torch.py (BootsTAPIR, stride 4, inside the mask of every object, all frame
pairs) on the RGB frames renamed 0_%05d, so that its outputs carry the names SoM's iPhone loader reads.

Each product is built in <scene>.partial and renamed when complete; an existing one is kept.
"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

SOM = Path(__file__).resolve().parents[2] / "third_party" / "shape-of-motion"
DA_MODEL = "LiheYoung/depth-anything-large-hf"  # Depth Anything v1, ViT-L
DA_REVISION = "27ccb0920352c0c37b3a96441873c8d37bd52fb6"  # its model.safetensors: sha256 bc27360a...de31b3
TAPIR_CKPT = "bootstapir_checkpoint_v2.pt"  # https://storage.googleapis.com/dm-tapnet/bootstap/, md5 c17a81a8...e1160
PRODUCTS = {"depth": "depth_da1", "tracks": "tracks2d_bootstapir"}
_PIPES = {}


def frame(t) -> str:
    return f"0_{t:05d}"


def mask_all(scene_dir):
    """(T, H, W) uint8 0/255: every object (segmentation != 0)."""
    return (np.load(Path(scene_dir) / "scene.npz")["seg"] != 0).astype(np.uint8) * 255


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def _device() -> str:
    import torch

    return torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"


def _pipeline(model, revision):
    """The depth-estimation pipeline, loaded once per process."""
    import torch
    from transformers import pipeline

    key = (str(model), revision)
    if key not in _PIPES:
        local = Path(model).is_dir()
        _PIPES[key] = pipeline(task="depth-estimation", model=str(model), revision=None if local else revision,
                               device="cuda" if torch.cuda.is_available() else "cpu")
    return _PIPES[key]


def depth(scene, out, som=SOM, model=DA_MODEL, revision=DA_REVISION) -> dict:
    """out/disp.npy of the scene directory `scene`; returns its record (input.json)."""
    import transformers

    sys.path.insert(0, str(Path(som) / "preproc"))
    import compute_depth  # SoM's preproc: to_uint16, UINT16_MAX

    pipe = _pipeline(model, revision)
    z = np.load(scene / "depth_z.npy").astype(np.float64)
    gt = 1.0 / z
    disp, fit = np.zeros(z.shape, np.float32), []
    for t in range(len(z)):
        image = Image.open(scene / "rgb" / f"{t:05d}.png")
        raw = pipe(image)["predicted_depth"]
        assert tuple(raw.shape) == image.size[::-1], raw.shape  # already get_depth_anything_disp's resize
        da = compute_depth.to_uint16(raw.cpu().numpy()) / compute_depth.UINT16_MAX
        ok = np.isfinite(gt[t])
        (a, b), *_ = np.linalg.lstsq(np.stack([da[ok], np.ones(ok.sum())], -1), gt[t][ok], rcond=None)
        disp[t] = a * da + b
        rms = np.sqrt(np.mean((disp[t][ok] - gt[t][ok]) ** 2))
        absrel = np.median(np.abs(1.0 / np.maximum(disp[t][ok], 1e-3) - z[t][ok]) / z[t][ok])
        fit.append({"a": float(a), "b": float(b), "rms_disp": float(rms), "median_absrel_z": float(absrel),
                    "nonpositive": float(np.mean(disp[t] <= 0)), "pixels": int(ok.sum())})
    np.save(out / "disp.npy", disp)
    local = Path(model).is_dir()
    return {"model": Path(model).name if local else model, "revision": None if local else revision,
            "som_script": {"preproc/compute_depth.py": sha256(Path(som) / "preproc/compute_depth.py")},
            "raw": "compute_depth.to_uint16(pipeline(image)['predicted_depth']) / 65535",
            "fit": "per frame lstsq disp = a * da + b vs 1 / depth_z, all finite pixels",
            "median_absrel_z": "with z = 1 / max(disp, 1e-3)", "transformers": transformers.__version__,
            "device": _device(), "frames": fit}


def tracks(scene, out, som=SOM, ckpt_dir=None) -> dict:
    """out/0_<a>_0_<b>.npy for every frame pair of the scene directory `scene`; returns its record (input.json)."""
    som = Path(som)
    ckpt_dir = Path(ckpt_dir or som / "preproc" / "checkpoints")
    masks = mask_all(scene)
    T = len(masks)
    with tempfile.TemporaryDirectory() as tmp:
        img, msk = Path(tmp) / "rgb", Path(tmp) / "mask"
        img.mkdir()
        msk.mkdir()
        for t in range(T):
            (img / f"{frame(t)}.png").symlink_to((scene / "rgb" / f"{t:05d}.png").resolve(strict=True))
            Image.fromarray(masks[t]).save(msk / f"{frame(t)}.png")
        cmd = [sys.executable, str(som / "preproc/compute_tracks_torch.py"), "--image_dir", str(img), "--mask_dir",
               str(msk), "--out_dir", str(out), "--model_type", "bootstapir", "--ckpt_dir", str(ckpt_dir)]
        subprocess.run(cmd, check=True)
    for a in range(T):
        p = {np.load(out / f"{frame(a)}_{frame(b)}.npy", mmap_mode="r").shape for b in range(T)}
        assert len(p) == 1 and next(iter(p))[0] >= 2, (a, p)  # SoM's loader needs >= 2 query tracks per frame
    return {"model": "bootstapir", "checkpoint": {TAPIR_CKPT: sha256(ckpt_dir / TAPIR_CKPT)},
            "som_script": {"preproc/compute_tracks_torch.py": sha256(som / "preproc/compute_tracks_torch.py")},
            "argv": ["--model_type", "bootstapir"], "grid_size": 4, "resize": [256, 256],
            "images": "rgb/%05d.png (3 channels) as 0_%05d.png", "masks": "segmentation != 0 as 0/255 png",
            "device": _device()}


def write_input(product, v1, scene, out=None, **kw) -> Path:
    """OUT/<depth_da1|tracks2d_bootstapir>/<scene>/ (OUT default V1/inputs) with input.json; kept if it exists."""
    final = Path(out or Path(v1) / "inputs") / PRODUCTS[product] / scene
    if final.exists():
        print(f"{final}: exists", flush=True)
        return final
    part = final.with_name(scene + ".partial")
    part.mkdir(parents=True, exist_ok=True)
    info = (depth if product == "depth" else tracks)(Path(v1) / "scenes" / scene, part, **kw)
    (part / "input.json").write_text(json.dumps({"product": PRODUCTS[product], "scene": scene, **info}, indent=1))
    part.rename(final)
    print(final, flush=True)
    return final
