# Scripts, outputs and code

Every entry point, what it writes, what a run directory holds, and a map of the code. Back to the
[README](../README.md).

## Scripts

Each runs as `python -m scripts.<name>` from the repository root. The post-training ones take a run of either input:
they read its `cfg.yaml` (`dynamic_shells/core/runmeta.py`) and reach its upstream through `scripts/_upstreams.py`.
All of them take `--data-dir` for data that moved.

| script | what it does | writes |
|---|---|---|
| `train --upstream som\|d3dgs --dataset D [--scene S] --work-dir RUN --stage init\|fit\|all [--init INIT] [--data-dir DIR] [--config C \| --no-recipe] [--name NAME] [--dry-run] [FLAG…]` | SoM: the init from the tracks, the fit warm-started from `--init`, or both in one run (`all`). D3DGS: the tracker (`init`), then the joint fit of every frame (`fit --init TRACKER`). The settings are the recipe's, another recipe file's, or none; flags on the command line win (an ablation is the recipe plus its flags); `--name` is recorded in `cfg.yaml`. Rerunning resumes, and refuses changed settings | `RUN/cfg.yaml`, `checkpoints/last.ckpt`, `meshes/live.npz`, SoM `scene_norm_dict.pth`, D3DGS `params.npz` |
| `evaluate RUN [--frames T,…] [--cameras C,…] [--videos]` | the Gaussians on the dataset's held-out views, with each renderer the run has (D3DGS: theirs, and ours), and their tracking (iPhone keypoints, MOVi-F 3D tracks) | `RUN/eval/gauss.json`, `eval/videos/` |
| `evaluate RUN --mesh NAME` | one mesh at every frame: size and components, smoothness, depth agreement with the Gaussians, the textured mesh's PSNR, SSIM and LPIPS (after `texture`; with a UV texture, the UV-textured mesh, and its per-face colours as `appearance_per_face`), MOVi-F's ground-truth depth, normal and track errors | `RUN/eval/mesh_NAME.json` |
| `evaluate main RUN [--mesh live\|tqslim] [--texture both\|fixed\|frame] [--textures DIR] [--heldout-masks ROOT]` | the paper's main-table evaluation of one mesh, on the protocol of [the paper's protocol files](reproduce.md#protocol-files): the mesh posed in the dataset's world, one colour per face fitted to the training views (`fixed`: one for the sequence; `frame`: per frame) and scored on the held-out views (PSNR, SSIM, LPIPS, full frame and masked); Kubric's ground-truth depth, normal and 3D-track errors; iPhone's keypoint tracking; roughness and components. `--textures` scores given textures instead of fitting them | `RUN/eval/paper_main_<mesh>.json`, the fitted textures and their seen faces in `eval/paper_main_<mesh>/textures/` |
| `extract RUN NAME [--no-taubin] [--no-qslim] [--taubin-iterations N] [--qslim-fraction F] [--qslim-target N]` | a mesh, by name: `live` (the loop's), or `tqslim`, the post-processing: `live`'s foreground Taubin-smoothed (λ 0.5, μ −0.53, 10 iterations, the same operator at every frame), then simplified by sequence QSlim to 41% of its faces, one connectivity for the whole sequence, no face flipped in any frame, the background unchanged; vertices stored per frame, with `fg_faces` and `face_label`. `--no-taubin` skips the smoothing (writes `qslim`), `--no-qslim` the simplification (writes `taubin`) | `RUN/meshes/NAME.npz`, `NAME_tNNN.ply` |
| `texture RUN MESH [--iters 3000] [--uv S]` | one colour per face, fitted to the training views; for `qslim` and `tqslim` also the UV texture of its foreground (one atlas for the sequence, S = 256 texels a side, every training view) | `RUN/textures/MESH/` (+ `uv.npz`, `texture.png`, `MESH_uv_tNNN.obj`) |
| `render RUN [--trajectory arc\|replay\|fixed] [--renderer own\|theirs]` | a video of the Gaussians along a trajectory | `RUN/renders/<trajectory>.mp4` |
| `benchmark --datasets D[,D…] --out OUT [--scenes S,… \| --subset NAME \| --smoke] [--gpus G,…] [--list \| --task-index I \| --report] [--paper] [--dry-run]` | every scene and seed of the datasets through the whole chain (train, evaluate, texture + evaluate of `live`, then extract, texture and evaluate of each `post` mesh; with `--paper`, `evaluate main` of each mesh on the protocol's scenes), resumable; `--report` tabulates the scores and the paper tables' means | `OUT/<dataset>/recipe/<scene>_s<seed>/` (D3DGS trackers in `OUT/<dataset>/init/recipe/`), each step's marker in `.bench/`, `OUT/report.csv` |

A command that does not apply to a run (no such mesh, a D3DGS run without its saved live mesh) exits 3 and writes
nothing. A refused or empty mesh still gets its `mesh_NAME.json`, with `ok: false` and a note.

## What a run holds

```
RUN/
├── cfg.yaml, cfg.launch-N.yaml   upstream, dataset, scene, seed, stage, init, row, then the resolved settings;
│                                 the code sha and build stamp of every launch
├── checkpoints/last.ckpt         resumable; `--stage fit --init RUN` warm-starts a new run from it
├── code/<sha>/                   the code as trained (recorded, never compared)
├── scene_norm_dict.pth           SoM: the scene normalisation the checkpoint lives in
├── events.out.tfevents.*         losses, val/psnr, and ds/<module>/* diagnostics
├── results/, videos/             SoM's validation outputs and training videos
├── meshes/<name>.npz             live.npz (the mesh trained in the loop, one connectivity posed to every frame) and
│                                 extracted meshes (tqslim.npz, qslim.npz, taubin.npz store their vertices per frame); <name>_tNNN.ply
├── textures/<name>/              faces_rgb.npy, fit.json, <name>.mp4 (input | shaded | textured), <name>_tNNN.ply;
│                                 tqslim, qslim: uv.npz (uv, faces_uv, uv_faces), texture.png (256², OBJ convention), .obj/.mtl
├── eval/gauss.json               novel views per renderer (headline: the one it trained with), tracking, notes
├── eval/mesh_<name>.json         size, shape, consistency, appearance, tracking, ground truth, per frame, ok
├── eval/paper_main_<name>.json   the paper's evaluation of mesh <name> (below); its textures in paper_main_<name>/
└── renders/<trajectory>.mp4
```

A `null` in an eval file means the key does not apply to the run's dataset; `notes` says why.

A D3DGS run keeps its upstream's layout and adds ours: `params.npz` (`means3D`, `rgb_colors`, `unnorm_rotations`
per frame, the rest from frame 0; with our modules `normals`, `occupancy` and `mip_filter` too, foreground rows
first), `cfg.yaml` with `upstream: d3dgs` and the stage (`init`: the tracker, `fit`: the joint fit), and
`meshes/live.npz`. The tracker also writes `frames/<t>.npz` (each finished frame, for resuming; dropped once
`params.npz` is written).

A D3DGS mesh is posed at frame t with its background at frame 0 (`--bg-pose frame0`, the default of `texture`,
`evaluate --mesh` and `extract`): their background term holds every later frame's background at
frame 0, and the meshes are built on frame 0. The Gaussians and their renders stay per frame, as trained.
`mesh_<name>.json` and `fit.json` record the posing (`bg_pose`, null on SoM, whose background is one static set).

## The paper's evaluation

`python -m scripts.evaluate main RUN [--mesh NAME]` scores a run of a scene of the paper's protocol (the five iPhone
scenes, the seven NVIDIA ones, Panoptic's six, MOVi-F's 58; another scene exits 3) as the paper's tables do
(`dynamic_shells/eval/`). Panoptic first needs its held-out foreground masks, `python -m scripts.data.panoptic_masks
SCENE` (into the scene's `heldout_fg/`). `RUN/eval/paper_main_<mesh>.json`:

- `table`: the printed cells. `mesh_tex_fixed` / `mesh_tex_frame` → `full` / `masked` → `psnr`, `ssim`, `lpips`
  (the fixed texture is the main table's, both are the Texture table's); Kubric `depth_absrel`, `depth_delta_1.05`,
  `normal_mean_deg`, `normal_med_deg`, `coverage`, `epe`, `pck_5cm`, `pck_10cm`, `avg_pck`; iPhone `epe`, `aj`,
  `avg_pck`; `roughness`, `topology_changes`, `component_changes`.
- `photometric`: `protocol` (`paper_v1`; Panoptic `paper_v1-near`: its scored renders drop faces nearer than 0.15 ×
  the scene radius), the scored `views`, and per texture the `aggregate` and `per_view` means of four variants:
  `unmasked` (the protocol's valid pixels), `masked` (× foreground), and `unmasked_seen` / `masked_seen`, which leave
  out the pixels of faces no training view sees (the variants the tables print on Kubric, iPhone and NVIDIA;
  Panoptic prints `unmasked` / `masked`); `unseen_frac`, `coverage`, the texture fits' records.
- `gt`, `gt_per_frame` (Kubric): `post/gt.py`'s depth and normal errors at every frame and their means; `tracking`
  (Kubric: movif-bench's 3D tracks; iPhone: Shape of Motion's keypoints).
- `shape` (roughness = the frame mean of `smooth_mean`, per frame), `connectivity`, `size`, `ok`, `notes`, `seconds`.

The other evaluations, `python -m scripts.evaluate tets|lidar|separation|carried RUN ...` (docs/reproduce.md), also
write into the run they score:

| file | from | holds |
|---|---|---|
| `eval/paper_tets.json` | `tets` | the tetrahedra measured (`mode`: shells, raw_torn, raw), the shares of nearly flat and inverted ones at the reference configuration, per frame and over the sequence, for all tets, the moving ones and those carrying a surface face, the shape energy's quantiles; `table`: `flat_pct`, `inverted_pct` |
| `eval/paper_lidar_<what>.json` | `lidar` | `masked` (foreground) and `full`: abs-rel per frame and per video, δ < 1.05, coverage, normal angles; `table`: the six cells. `<what>` = the mesh's name, `frames`, `gaussians` or `prior` |
| `eval/paper_separation_<mesh>.json` | `separation` | `scores`: apart, intact and apart-and-intact at ζ = 0.9 / 0.75 / 0.5, their counts; null on a scene without a contact pair |
| `meshes/causal/` | `separation --mesh causal` | the causal cuts' meshes per frame (run frame; `meta.json`: the frames whose connectivity changes) |
| `eval/carried_tsdf_t0.npz`, `meshes/carried.npz`, `eval/mesh_carried.json` | `carried` | the frame-0 TSDF (dataset world), the carried mesh (its vertices per frame), its standard mesh evaluation |
| `eval/paper_carried_<name>.json` | `carried` | the TSDF and carry settings, Flipped per frame; `table`: `aj`, `epe`, `flipping`, `flipped` |

## Code map

The packages in detail, how a module is laid out, and where to start reading.

```
dynamic_shells/         the method; imports no upstream
├── plugin/             module protocol, config groups, step context, the hook sequence drivers call (hooks.py),
│                       what a wrapper provides (contract.py), the resolver of the recipe and datasets
│                       (recipe.py)
├── core/               the --core.* modules (launch settings, robustness), the pose helpers, run state
│                       (checkpoint.py: atomic writes, every RNG), a run's identity from its cfg.yaml (runmeta.py),
│                       the fit loop SoM and the D3DGS fit share (fit.py), the frozen-shell schedule (freeze.py)
├── rendering/          τ-isosurface rasterizer, 3D mip filter, camera conventions
├── losses/
│   ├── geometry/       isosurface loss, depth-normal consistency, normal field, normal prior
│   ├── rigidity/       pivot-graph edge rigidity
│   ├── tracks/         half-pixel 2D track targets
│   └── mesh/           the terms on the mesh in the loop: tet shape and inversion, Laplacian, ARAP, depth and
│                       normal agreement, monocular priors
├── particle_control/   transmittance pruning
├── milo/               the mesh in the loop: pivots, Delaunay, persistent components, marching tets, occupancy,
│                       mesh raster and texture; Taubin smoothing (taubin.py); causal tearing for the separation
│                       evaluation (causal.py)
├── shared/             state several modules read: pivot graph, per-step tensors, camera cache
└── post/               after training, once for both inputs: evaluate, extract, texture, render, the mesh
                        metrics (metrics.py, tet_stats.py), MOVi-F's ground-truth errors (gt.py), the RunView a
                        wrapper provides (view.py)
som_wrapper/            everything that knows Shape of Motion: bootstrap, data, config assembly, and its Trainer,
                        SceneModel and GaussianParams extended with the hook points; its datasets and stages
                        (api.py), a run as a RunView (view.py), MOVi-F's layouts and ground truth (movif.py)
d3dgs_wrapper/          everything that knows Dynamic 3D Gaussians: bootstrap (upstream.py), Panoptic data, frame 0
                        from Gaussian Wrapping (gw0.py), the scene and trainer façade over their params (scene.py),
                        the tracker (track.py), the joint fit (refine.py), its stages (api.py) and RunView (view.py)
scripts/                train, evaluate, extract, texture, render, benchmark (either input, through
                        _upstreams.py, the one file naming both wrappers), install.sh/.ps1,
                        frame0 (Panoptic frame 0 with Gaussian Wrapping)
configs/                recipe.yaml (the method),
                        datasets.yaml (each dataset's folder, scenes, seeds, protocol and smoke subset)
third_party/            shape-of-motion, gaussian-wrapping (the τ rasterizer and nvdiffrast), dynamic-3d-gaussians
                        and its rasterizer, patches/
```

Module `group.leaf` has the flags `--group.leaf.*`. In each folder, `modules.py` holds its modules' flags (`Cfg`),
`requires` and trainer hooks, and `leaf.py` holds the math, which is plain torch. `milo/` is the exception: its one
module is the driver, `milo/loop.py`.

Suggested reading order:

1. `dynamic_shells/plugin/module.py`, the module protocol.
2. One module end to end: `Isosurface` in `losses/geometry/modules.py`, then `losses/geometry/isosurface.py`.
3. The hook points in `som_wrapper/trainer.py`.
4. `milo/loop.py`, which drives the mesh in the loop.
5. A run end to end: `scripts/train.py` → `dynamic_shells/plugin/recipe.py` → `som_wrapper/api.py`;
   `scripts/evaluate.py` → `dynamic_shells/post/evaluate.py` over `som_wrapper/view.py`.

A new term is one leaf file and one class in its folder's `modules.py`, off by default; turning it on is one line of
`configs/recipe.yaml` (or a flag on the command line, to try it).
