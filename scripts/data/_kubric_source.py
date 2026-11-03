# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Kubric MOVi-F, from the public TFDS release to one directory per scene (`docs/data/kubric.md`).

fetch: one TFDS config's metadata and one split's shards from the public bucket gs://kubric-public, each file checked
against the bucket's md5, plus MANIFEST.tsv. convert: that folder, read with `tfds.builder_from_directory` in TFDS read
order (shuffle_files=False), into V1/scenes/<video_name>/ and V1/scenes.txt (every scene, in read order).
"""
import base64
import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

BUCKET = "kubric-public"
DATASET, VERSION = "movi_f", "1.0.0"
PIXEL_OFFSET = 0.25  # at 256 px, stored non-RGB pixel (i, j) lies at raster (j + 0.25, i + 0.25)
BLENDER_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


# ---------------------------------------------------------------------------------------------- fetch
def objects(prefix):
    """The bucket's objects under prefix (GCS JSON API), with name, size, md5Hash and crc32c."""
    token = ""
    while True:
        q = {"prefix": prefix, "fields": "items(name,size,md5Hash,crc32c),nextPageToken"}
        if token:
            q["pageToken"] = token
        url = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o?" + urllib.parse.urlencode(q)
        with urllib.request.urlopen(url, timeout=60) as r:
            d = json.load(r)
        yield from d.get("items", [])
        token = d.get("nextPageToken")
        if not token:
            return


def fetch_object(obj, dest) -> str:
    """dest/<basename> of obj, downloaded unless a file with the bucket's md5 is there; returns that md5."""
    out = dest / Path(obj["name"]).name
    want = base64.b64decode(obj["md5Hash"]).hex()
    if out.exists() and hashlib.md5(out.read_bytes()).hexdigest() == want:
        return want
    url = f"https://storage.googleapis.com/{BUCKET}/" + urllib.parse.quote(obj["name"])
    tmp = out.with_suffix(out.suffix + ".part")
    h = hashlib.md5()
    with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 22):
            h.update(chunk)
            f.write(chunk)
    if h.hexdigest() != want:
        raise RuntimeError(f"md5 mismatch: {obj['name']}")
    tmp.rename(out)
    return want


def keep(name, prefix, split) -> bool:
    """The split's shards and every non-shard file (dataset_info.json, features.json, labels)."""
    return name != prefix and ("-" + split + ".tfrecord" in name or ".tfrecord" not in name)


def fetch(root, res="256x256", split="validation") -> Path:
    """root/<res>/1.0.0 = gs://kubric-public/tfds/movi_f/<res>/1.0.0/'s metadata and `split` shards + MANIFEST.tsv."""
    prefix = f"tfds/{DATASET}/{res}/{VERSION}/"
    dest = Path(root) / res / VERSION
    dest.mkdir(parents=True, exist_ok=True)
    todo = [o for o in objects(prefix) if keep(o["name"], prefix, split)]
    rows = []
    for i, o in enumerate(todo):
        md5 = fetch_object(o, dest)
        rows.append(f"{Path(o['name']).name}\t{o['size']}\t{md5}\t{o['crc32c']}")
        print(f"[{i + 1}/{len(todo)}] {o['name']}", flush=True)
    (dest / "MANIFEST.tsv").write_text("file\tbytes\tmd5\tcrc32c_b64\n" + "\n".join(rows) + "\n")
    return dest


# ---------------------------------------------------------------------------------------------- convert
def quat_to_rot(q):
    """(..., 4) wxyz -> (..., 3, 3)."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def cameras(focal_length, sensor_width, positions, quaternions, w, h):
    """Kubric's Blender cameras -> raster K (cx = W/2) and OpenCV c2w, w2c, float64."""
    f = float(focal_length) / float(sensor_width) * w
    K = np.array([[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]])
    c2w = np.tile(np.eye(4), (len(positions), 1, 1))
    c2w[:, :3, :3] = quat_to_rot(quaternions.astype(np.float64))
    c2w[:, :3, 3] = positions
    c2w = c2w @ BLENDER_TO_CV
    return K, c2w, np.linalg.inv(c2w)


def ray_to_z(d, K):
    """Ray distance at each stored pixel -> z, on the ray through raster (j + offset, i + offset)."""
    h, w = d.shape[-2:]
    u = np.arange(w) + PIXEL_OFFSET
    v = np.arange(h) + PIXEL_OFFSET
    x = (u[None, :] - K[0, 2]) / K[0, 0]
    y = (v[:, None] - K[1, 2]) / K[1, 1]
    return (d / np.sqrt(1.0 + x * x + y * y)).astype(np.float32)


def _str(v):
    return v.decode() if isinstance(v, bytes) else str(v)


def video_name(ex) -> str:
    return _str(ex["metadata"]["video_name"])


def convert_one(ex, index, out) -> str:
    """out/<video_name>/{scene.npz, cams.npz, depth_z.npy, rgb/%05d.png} of one TFDS example (numpy)."""
    md, cam, inst = ex["metadata"], ex["camera"], ex["instances"]
    name = video_name(ex)
    d = out / name
    (d / "rgb").mkdir(parents=True, exist_ok=True)
    rgb = ex["video"]
    T, H, W = rgb.shape[:3]
    depth_u16 = ex["depth"][..., 0]
    depth_range = np.asarray(md["depth_range"], np.float32)
    meta = {k: (v.decode() if isinstance(v, bytes) else np.asarray(v).tolist()) for k, v in md.items()}
    meta.update(tfds_index=index, background=_str(ex["background"]))
    np.savez_compressed(
        d / "scene.npz",
        rgb=rgb, depth_u16=depth_u16, depth_range=depth_range, seg=ex["segmentations"][..., 0],
        fflow_u16=ex["forward_flow"], bflow_u16=ex["backward_flow"],
        fflow_range=np.asarray(md["forward_flow_range"], np.float32),
        bflow_range=np.asarray(md["backward_flow_range"], np.float32),
        normal_u16=ex["normal"], objcoord_u16=ex["object_coordinates"],
        cam_focal_length=cam["focal_length"], cam_sensor_width=cam["sensor_width"],
        cam_field_of_view=cam["field_of_view"], cam_positions=cam["positions"], cam_quaternions=cam["quaternions"],
        inst_positions=inst["positions"], inst_quaternions=inst["quaternions"], inst_bboxes_3d=inst["bboxes_3d"],
        inst_visibility=inst["visibility"], inst_is_dynamic=inst["is_dynamic"], inst_scale=inst["scale"],
        inst_image_positions=inst["image_positions"],
        inst_asset_id=np.array([_str(a) for a in inst["asset_id"]]),
        inst_category=inst["category"], meta_json=json.dumps(meta))
    K, c2w, w2c = cameras(cam["focal_length"], cam["sensor_width"], cam["positions"], cam["quaternions"], W, H)
    np.savez(d / "cams.npz", K=K, c2w=c2w, w2c=w2c)
    ray = depth_u16.astype(np.float64) / 65535.0 * (depth_range[1] - depth_range[0]) + depth_range[0]
    np.save(d / "depth_z.npy", ray_to_z(ray, K))
    for t in range(T):
        Image.fromarray(rgb[t]).save(d / "rgb" / f"{t:05d}.png")
    return name


def convert(tfds_dir, v1, scenes=None, split="validation") -> list[str]:
    """V1/scenes/<name>/ for every example of the split (or only the names in `scenes`), and V1/scenes.txt: every
    name in TFDS read order. Returns that list."""
    import tensorflow_datasets as tfds

    v1 = Path(v1)
    ds = tfds.builder_from_directory(str(tfds_dir)).as_dataset(split=split, shuffle_files=False)
    wanted = set(scenes or ())
    names = []
    for i, ex in enumerate(tfds.as_numpy(ds)):
        name = video_name(ex)
        if not wanted or name in wanted:
            convert_one(ex, i, v1 / "scenes")
            print(f"[{i}] {name}", flush=True)
        names.append(name)
    assert len(set(names)) == len(names), "duplicate video_name"
    missing = wanted - set(names)
    if missing:
        raise ValueError(f"not in the {split} split: {sorted(missing)}")
    v1.mkdir(parents=True, exist_ok=True)
    (v1 / "scenes.txt").write_text("\n".join(names) + "\n")
    return names
