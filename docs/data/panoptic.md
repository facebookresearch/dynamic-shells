# CMU Panoptic

The multi-view benchmark: six Panoptic sequences as Dynamic 3D Gaussians distributes them, plus two things we make from
public inputs only: held-out foreground masks and the Gaussian Wrapping fit of frame 0. Back to [Data](../data.md).

**Terms.** The [CMU Panoptic Studio](http://domedb.perception.cs.cmu.edu/) data is shared for research only: it
cannot be used commercially, nor redistributed (modified or not) without the organizers' permission. Dynamic 3D
Gaussians' data.zip is derived from it; we redistribute none of it.

## Download

Dynamic 3D Gaussians' [data.zip](https://omnomnom.vision.rwth-aachen.de/data/Dynamic3DGaussians/data.zip) (from its
[repository](https://github.com/JonathonLuiten/Dynamic3DGaussians)), unpacked into `data/panoptic/<scene>/` (or under
`$DS_DATA`): basketball, boxes, football, juggle, softball, tennis. Each scene holds 150 frames of 31 cameras:

| files | what |
|---|---|
| `train_meta.json`, `test_meta.json` | per frame the camera ids, intrinsics `k`, world-to-camera `w2c`, image size; 27 training cameras, 4 held out (0, 10, 15, 30) |
| `ims/<cam>/<t:06d>.jpg` | the images |
| `seg/<cam>/<t:06d>.png` | foreground segmentation of the training cameras |
| `init_pt_cld.npz` | the initial point cloud |

## What we make from it

**Held-out foreground masks.** The dataset has no segmentation for the four held-out cameras, which the masked
metrics need. We carve the visual hull of the 27 training segmentations at every frame and cast it into the held-out
cameras: a 4 cm grid over the room, then a 1 cm grid over that hull's box; a voxel is kept when at least 8 training
cameras see it and every one of them projects it inside its segmentation; a held-out pixel is foreground when its ray
hits a kept voxel. Only the dataset's segmentations and calibration are used (no reconstruction):

```bash
python -m scripts.data.panoptic_masks basketball boxes football juggle softball tennis [--validate]
```

It writes `data/panoptic/<scene>/heldout_fg/<cam>/<t:06d>.png` (`--out ROOT` writes `ROOT/<scene>/` instead, which
the evaluation reads with `--heldout-masks ROOT`), and beside them `hull.json` (per frame the grid and voxel counts;
with `--validate`, a leave-one-camera-out IoU against the training segmentations) and `hull/<t:06d>.npz`, about
15 min a scene.

**Frame 0.** The tracker starts from Gaussian Wrapping's fit of frame 0, read from
`data/panoptic-frame0/<scene>/frame_0000/point_cloud/iteration_30000/point_cloud.ply`. The tracker makes it
on first use (`scripts/frame0.py`, from the same data);
[Frame 0 from Gaussian Wrapping](#frame-0-from-gaussian-wrapping) below has the recipe and how the tracker reads it.

## Protocol

The held-out cameras 0, 10, 15 and 30 at every frame, full images, Dynamic 3D Gaussians' metrics on full frames
(its `calc_psnr` / `calc_ssim`, LPIPS-VGG) and Shape of Motion's masked metric classes on the held-out masks. Mesh
renders drop the faces with a vertex nearer to the camera than 0.15 x the scene radius (the held-out cameras' dome
housings; 0.50 m on these scenes). `configs/protocols/paper/views/panoptic/` lists the scored views.

## Frame 0 from Gaussian Wrapping

The multi-view tracker does not fit frame 0 itself: it starts from Gaussian Wrapping's fit of that frame, converted
into Dynamic 3D Gaussians' parameters (`d3dgs_wrapper/gw0.py`).

### What the tracker reads

`--gw0-root ROOT` (the recipe: `panoptic-frame0`, under the data root) names one Gaussian Wrapping fit per scene:

```
ROOT/<scene>/frame_0000/point_cloud/iteration_30000/point_cloud.ply
```

The fit is Gaussian Wrapping's on frame 0's 27 training cameras of
the scene (`train_meta.json`), 30,000 iterations, initialised from the dataset's `init_pt_cld.npz`, at full
resolution with the principal point respected, SH degree 3, bounded opacity and no segmentation mask. It shares the
dataset's world frame, units and cameras, so nothing is re-aligned.

### Making frame 0

`scripts/frame0.py` trains it, one scene at a time, into that layout. The tracker runs it when the scene's frame 0
is missing; by hand:

```bash
python -m scripts.frame0 --scene juggle --out data/panoptic-frame0
```

`--recipe shells` (the default) is the method's frame 0: Gaussian Wrapping plus the terms every later stage trains,
the isosurface loss at the fits' weight and form (0.05; tau pair drawn in [0.1, 0.95], normal-corrected gap) and the
mesh in the loop with its depth and normal losses, tet shape 0.01 and Laplacian 50; no transmittance pruning at frame
0 (the fit prunes, as SoM's). `--recipe gw` is plain Gaussian Wrapping. Both train 30,000 iterations with Gaussian
Wrapping's flags (`--rasterizer ours`, per-camera exposure, at most 6M Gaussians), seed 42, about 15 min (`gw`) and
45 min (`shells`) on an A100; a rerun resumes from the 15-minute checkpoint.

It trains in the method's environment: `scripts/install.sh` puts Gaussian Wrapping's package with our patch in
`.build/gw-frame0/` and builds its extensions from the pinned submodules and our patches
(`third_party/patches/gw-frame0.patch`, `gw-ours-frame0.patch`, `gw-radegs-frame0.patch`,
`gw-simple-knn-frame0.patch`), and Tetra-NeRF's tetrahedralization for the mesh in the loop
(`gw-tetra-frame0.patch`). The patches give the
code the paper's frame-0 fits ran; it differs only in comments, in where TensorBoard writes (the run's directory)
and in the name RaDe-GS's rasterizer is installed under (Dynamic 3D Gaussians' has its old name), and the τ
rasterizer is the method's (with `gw-ours-backward-nan-guards.patch`).

### What converts

Gaussian Wrapping and Dynamic 3D Gaussians share every activation that matters, so five of D3DGS's six per-Gaussian
keys are the cloud's own numbers:

| D3DGS | Gaussian Wrapping | |
|---|---|---|
| `means3D` | `x, y, z` | the dataset's world frame, both |
| `log_scales` | `scale_0..2` | both `exp` |
| `logit_opacities` | `opacity` | both `sigmoid`; saturated values clamped to ±30 and counted |
| `unnorm_rotations` | `rot_0..3` | both wxyz, normalised at use |
| `rgb_colors` | `f_dc_0..2` | `0.28209479177387814 · dc + 0.5`, clipped to [0, 1] |
| `seg_colors` | — | a k-NN vote (k = 8) from `init_pt_cld.npz`'s segmentation column; a tie is background |
| `cam_m`, `cam_c` | — | zeros, then fitted at frame 0 |

The higher SH bands, Gaussian Wrapping's 3D filter and its extra features are read and checked, not mapped: D3DGS
has no slot for them. Before training, `gw0.validate` checks the file (binary PLY, the expected properties in order,
no truncation), the converted layout (finite values, both parts non-empty, unit quaternions), and the world: the
cloud sits inside the dataset's frame-0 cloud, and the 3D filter recomputed from the converted means and the 27
cameras reproduces the file's own within 5 % (median), so a wrong frame, unit or camera convention cannot pass.
`RUN/gw0.json` records the source path and sha256, what was dropped, the segmentation statistics and every check.

### What the tracker does with it

- Frame 0 is not fitted: D3DGS's density control never runs there, and our terms are on from the first iteration.
- An adaptation phase of `--gw0-adapt-iters` (5,000) iterations trains only what Gaussian Wrapping cannot supply:
  our normals and occupancy, the appearance (`--gw0-train-appearance`, on in the recipe) and the per-camera exposure.
  The mesh starts after `--normal-warmup` (3,000) iterations.
- Then D3DGS's rigidity graph is built on that geometry, the shell freezes, and frames 1.. run their loss plus our
  terms, as in a stock tracker.
- The outputs are the tracker's usual ones: `frames/`, `checkpoints/last.ckpt`, `params.npz`, `meshes/live.npz`.
