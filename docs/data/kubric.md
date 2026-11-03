# Kubric MOVi-F

How to rebuild our MOVi-F benchmark (movif-bench v1) from the public data. It holds 147 synthetic scenes with
ground-truth depth, cameras and 3D tracks; the `movif` and `movif_gtd` datasets train and are scored on them. We host
none of it. Every file is a deterministic function of the public release, except the two learned training inputs
(see [Reproducibility](#reproducibility)). Back to [data](../data.md).

**Terms.** MOVi-F and Kubric are Google Research's, under the terms in the
[Kubric repository](https://github.com/google-research/kubric); we redistribute none of the data.

## Sources

| what | exact source |
|---|---|
| scenes | [Kubric](https://github.com/google-research/kubric) MOVi-F (`challenges/movi`). TFDS name `movi_f`, config `256x256`, version `1.0.0`, split `validation`: 147 videos of 24 frames at 256 × 256. They live in the public bucket `gs://kubric-public/tfds/movi_f/256x256/1.0.0/`: 32 shards `movi_f-validation.tfrecord-000NN-of-00032` (3.9 GB) plus `dataset_info.json`, `features.json` and `instances-category.labels.txt` |
| monocular depth | Depth Anything v1, ViT-L: [`LiheYoung/depth-anything-large-hf`](https://huggingface.co/LiheYoung/depth-anything-large-hf) at revision `27ccb0920352c0c37b3a96441873c8d37bd52fb6` (`model.safetensors` sha256 `bc27360a3e6906e5ddd8f618e2dcde11362327361918b8f76793e42e25de31b3`) |
| 2D tracks | BootsTAPIR, [`bootstapir_checkpoint_v2.pt`](https://storage.googleapis.com/dm-tapnet/bootstap/bootstapir_checkpoint_v2.pt) (218,886,140 bytes, md5 `c17a81a817601b95d61a8559e28d1160`), run by Shape of Motion's `preproc/compute_tracks_torch.py` at the pinned `579753e` |

## Install

`fetch`, `convert` and `gt` need only numpy and Pillow, and `convert` also needs TensorFlow Datasets. A small
environment of their own is enough. We used tensorflow-cpu 2.21.0 and tensorflow-datasets 4.9.10:

```bash
python3 -m venv .venv-tfds && .venv-tfds/bin/pip install tensorflow-cpu tensorflow-datasets numpy pillow
```

`inputs` runs Shape of Motion's preprocessing. It needs the main environment ([install.md](../install.md)), the
preprocessing extras, and the BootsTAPIR checkpoint, which goes where SoM's `preproc/setup_dependencies.sh` puts it:

```bash
pip install transformers==4.46.3 mediapy==1.2.7 einshape==1.0
wget -P third_party/shape-of-motion/preproc/checkpoints \
    https://storage.googleapis.com/dm-tapnet/bootstap/bootstapir_checkpoint_v2.pt
```

## Regenerate

Run from the repository root. `data/` stands for the data root (or `$DS_DATA`):

```bash
.venv-tfds/bin/python -m scripts.data.kubric_benchmark fetch data/movi_f   # data/movi_f/256x256/1.0.0, MANIFEST.tsv
.venv-tfds/bin/python -m scripts.data.kubric_benchmark convert data/movi_f/256x256/1.0.0 data/movif-bench/v1  # ~3 min
.venv-tfds/bin/python -m scripts.data.kubric_benchmark gt data/movif-bench/v1 --jobs 16                       # seconds
python -m scripts.data.kubric_benchmark inputs data/movif-bench/v1     # main environment, GPU, ~40 s a scene
python -m som_wrapper.movif layout data/movif-bench/v1 data/movif/depth_da1 movif               # training layouts
python -m som_wrapper.movif layout data/movif-bench/v1 data/movif/depth_gt movif_gtd
```

- `... all data/movi_f data/movif-bench/v1` runs the first four in turn, in one environment that has both.
- Every step after `fetch` takes `--scenes A,B`; the default is every scene in `scenes.txt`. `convert` reads the whole
  split either way, and always writes `scenes.txt`.
- On a cluster, run `inputs` on one GPU per scene (`--scenes S`).
- `inputs` keeps the scenes it has already written, so rerunning it resumes; `fetch` skips files whose md5 already
  matches; `convert` and `gt` rewrite every scene.
- `--da-model DIR` and `--tapir-ckpt-dir DIR` read local copies of the two checkpoints.

## Training layouts

`python -m som_wrapper.movif layout V1 data/movif/depth_da1 movif` (and `... data/movif/depth_gt movif_gtd`) writes
Shape of Motion layouts of V1's scenes. `movif` trains on the Depth Anything disparity (`inputs/depth_da1`).
`movif_gtd` trains on the ground-truth depth: 1/z of `depth_z.npy`, which the layout computes itself. Both use the
BootsTAPIR tracks, the ground-truth cameras and the mask of every object (seg ≠ 0).

The ground truth stays in `data/movif-bench/v1/`. In [`configs/datasets.yaml`](../../configs/datasets.yaml), each
dataset's folder is `movif/depth_da1` or `movif/depth_gt`. A layout records V1's absolute path in its `movif.json`
(where the evaluation reads the ground truth), so make the layouts once V1 is in place.

## Scene sets

[`configs/protocols/paper/`](../../configs/protocols/paper/) holds the paper's MOVi-F scene sets, by these scene names:
- `kubric56.json`: the 56 scenes in which two objects touch and later separate (5 cm contact, 10 cm apart), which
  every Kubric table averages over;
- `kubric_contact.json`: the same scenes with the criterion and each scene's contact events;
- `kubric_apart.json`: the object-object contact pairs (46 of the scenes) and their apart frames, for the separation
  table.

The view files (`views/movif/`) also cover 5025 and 562, the scenes of the quick examples.

## Files

`V1/scenes.txt`: the 147 scene names (MOVi-F's `video_name`), in TFDS read order (`shuffle_files=False`).

`V1/scenes/<scene>/`, written by `convert`:
- `scene.npz`: MOVi-F's layers as released. They are only unstacked, with no conversion:
  - `rgb` (24, H, W, 3) uint8.
  - `depth_u16` (24, H, W) uint16 and `depth_range` (2,): ray distance d = u16 / 65535 · (max − min) + min.
  - `seg` (24, H, W) uint8: 0 is the background (dome, floor), k + 1 is instance k.
  - `fflow_u16`, `bflow_u16` (24, H, W, 2) and their `*_range`; `normal_u16` (24, H, W, 3) in the world frame,
    n = u16 / 65535 · 2 − 1; `objcoord_u16` (24, H, W, 3).
  - The cameras: `cam_focal_length`, `cam_sensor_width`, `cam_field_of_view`, `cam_positions` (24, 3) and
    `cam_quaternions` (24, 4) wxyz.
  - The instances: `inst_positions` (K, 24, 3), `inst_quaternions` (K, 24, 4) wxyz, `inst_bboxes_3d`,
    `inst_visibility`, `inst_image_positions`, `inst_is_dynamic`, `inst_scale`, `inst_asset_id` and `inst_category`.
  - `meta_json`: MOVi-F's metadata plus `tfds_index` and `background`.
- `cams.npz`: the only camera convention methods see. `K` (3, 3) is in raster pixels (fx = fy = focal_length /
  sensor_width · W, cx = cy = W/2). `c2w` and `w2c` (24, 4, 4) are float64 OpenCV cameras (x right, y down, z
  forward).
- `depth_z.npy` (24, H, W) float32: z-depth at each stored pixel's true location (below).
- `rgb/00000.png` to `rgb/00023.png`.

`V1/gt/<scene>/`, written by `gt`:
- `queries.npz`: `query` (N, 3) float32 [t, x, y] in raster coordinates; `pix` (N, 2) int32, the stored pixel
  [i, j]; `inst` (N,) int16.
- `gt.npz`: `xyz` (N, 24, 3) float32 in the world frame; `uv` (N, 24, 2) float32 in raster coordinates; `vis`
  (N, 24) bool; `moving` (N, 24) bool.

`V1/inputs/`, written by `inputs`:
- `depth_da1/<scene>/disp.npy` (24, H, W) float32: Depth Anything disparity, fitted to the GT disparity. `input.json`
  records the model, the versions and each frame's fit.
- `tracks2d_bootstapir/<scene>/0_<a>_0_<b>.npy` (P_a, 4) float32, in SoM's format: x, y, occlusion logit and
  expected-distance logit in frame b of frame a's query points. `input.json` records the checkpoint's sha256.

## Conventions

- **Pixels.** Raster coordinates put pixel i's centre at i + 0.5, and K has cx = W/2. At 256 px the non-RGB layers
  (depth, segmentation, flow, normals, object coordinates) are nearest samples of Kubric's 512 px render. So stored
  pixel (i, j) lies at raster (j + 0.25, i + 0.25). RGB is a 2 × 2 average centred at (j + 0.5, i + 0.5).
- **Depth.** MOVi-F's depth is the distance from the camera centre. `depth_z.npy` holds z along the ray through
  (j + 0.25, i + 0.25).
- **Cameras.** Kubric's cameras are Blender c2w with wxyz quaternions; the OpenCV c2w is c2w_blender · diag(1, −1, −1, 1).
- **Queries.** A query is an object pixel (seg ≠ 0) on the stride-4 stored grid, i, j ∈ {0, 4, 8, ...}, of every
  frame, at (j + 0.25, i + 0.25). It is tracked to all 24 frames.
- **Ground-truth position.** X = c2w_t · unproject(z). Its instance k = seg − 1 carries it rigidly:
  X(t') = R_k(t') R_k(t)ᵀ (X − p_k(t)) + p_k(t').
- **Visibility.** Kubric's point-tracking rule (`challenges/point_tracking/dataset.py`): in front of the camera; in
  frame; not occluded by depth (the max ray depth of the 4 stored samples around the point must be at least 0.99 × its
  distance) or by segment (its instance must be among those 4); and not facing away (the trust_sn test). We change one
  thing: the 4 neighbours are the stored samples around the point, floor(raster − 0.25) and +1, where Kubric takes
  floor(raster − 0.5) for samples at pixel centres.
- **Moving.** A query is moving at t' when it lies more than 0.05 from its query-frame position. This uses the stored
  float32 `xyz`, differenced in float64.
- **Depth Anything input.** SoM's `compute_depth.get_depth_anything_disp(ret_type="uint16")`: the transformers
  depth-estimation pipeline, which already returns the depth at the image size, then SoM's `to_uint16` min-max
  quantisation, read back / 65535. Under transformers 4.46.3 that function's own resize fails on the pipeline's 2D
  output, so its body is inlined. Then each frame gets disp = a · da + b, fitted by least squares to the GT disparity
  1/z over every pixel; the result is unclamped.
- **2D tracks.** SoM's `compute_tracks_torch.py` with BootsTAPIR: stride 4, inside the mask of every object
  (seg ≠ 0), all frame pairs, on the RGB frames renamed `0_%05d`.

## Reproducibility

We regenerated the benchmark with these commands and compared it with the one in the paper:
- `fetch`'s `MANIFEST.tsv` was byte-identical.
- `convert` and `gt` reproduced every file of all 147 scenes byte for byte under Python 3.12. Under Python 3.10, only
  the version field of the `.npz` zip headers differed; the arrays were the same.
- `depth_da1` was bit-identical on an A100 (torch 2.8.0, transformers 4.46.3).
- BootsTAPIR's GPU kernels are not deterministic: two runs of the same code on the same A100 differ, and a rerun of
  the code that made our files differs from them by as much. On five scenes, 82 to 91% of the track entries were
  bit-identical, 99% were within 0.06 px, and 99.9% were within 1.2 px. Of the points visible in both runs, fewer than
  4 in 10⁵ moved by more than 1 px (at most 2.9 px), and visibility differed for at most 5 in 10⁵ entries.

A spot check after `convert` and `gt`:

```text
sha256sum data/movif-bench/v1/scenes/5025/depth_z.npy data/movif-bench/v1/gt/5025/gt.npz
8f232608a9c93dff845ead932dc68cccbc9d8a8b990ba96dfb811875da5f772b  .../scenes/5025/depth_z.npy
53611d5672ec7b54739cd872291034913f6d7afdf82442f63ed7cbda45b46864  .../gt/5025/gt.npz
```
