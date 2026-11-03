# Reproducing the paper

Every number in the paper comes from this repository at one seed (42) per scene: the method is
[`configs/recipe.yaml`](../configs/recipe.yaml), each ablation the recipe plus a few flags, and each evaluation the
protocol [`configs/datasets.yaml`](../configs/datasets.yaml) names for the dataset. Back to the [README](../README.md).

## One scene

```bash
# One video: the recipe, then an ablation (the same command plus its flags: here the tet shape terms off)
python -m scripts.train --upstream som --dataset movif --scene 5025 --work-dir runs/recipe/5025 --stage all
python -m scripts.train --upstream som --dataset movif --scene 5025 --work-dir runs/no_tet/5025 --stage all \
    --mesh.canonical.w-shape 0 --mesh.posed.w-shape 0 --mesh.motion.w-volume 0

# Multi-view: the tracker, then the joint fit of every frame from it
python -m scripts.train --upstream d3dgs --dataset panoptic --scene juggle --work-dir runs/tracker/juggle --stage init
python -m scripts.train --upstream d3dgs --dataset panoptic --scene juggle --work-dir runs/recipe/juggle \
    --stage fit --init runs/tracker/juggle

# Then, per run
python -m scripts.evaluate RUN && python -m scripts.texture RUN live && python -m scripts.evaluate RUN --mesh live
python -m scripts.extract RUN tqslim && python -m scripts.texture RUN tqslim && python -m scripts.evaluate RUN --mesh tqslim
```

`--dry-run` prints a command's settings without training. The recipe's `post` makes one more mesh from every fit,
`tqslim` (the post-processing: the live mesh's foreground Taubin-smoothed, then simplified by sequence QSlim, with its
UV texture); the method's mesh is `live`.

## Whole benchmarks

`scripts.benchmark` runs the commands above for every scene and seed of the datasets, and the table of their scores
(the README's [Benchmarks](../README.md#benchmarks) has the options):

```bash
python -m scripts.benchmark --datasets iphone,nvidia,panoptic,movif --out runs/bench --gpus 0,1,2,3   # the method
python -m scripts.benchmark --datasets iphone,nvidia,panoptic,movif --out runs/bench --report
python -m scripts.benchmark --datasets movif --out runs/no_edge \
    --train-flag=--rigidity.rigid-edge.w --train-flag=0                                                 # an ablation
```

## The paper's tables

The main table, the Texture table and the Kubric table read `RUN/eval/paper_main_<mesh>.json`
(`python -m scripts.evaluate main`, [code.md](code.md#the-papers-evaluation)), on the paper's protocol
([below](#protocol-files)). Panoptic's masked cells need its held-out masks once:

```bash
python -m scripts.data.panoptic_masks basketball boxes football juggle softball tennis   # ~15 min a scene on a GPU
python -m scripts.evaluate main RUN                  # the method's mesh (live); the gray row: --mesh tqslim
python -m scripts.benchmark --datasets iphone,nvidia,panoptic,movif --out runs/bench --paper   # every run, then
python -m scripts.benchmark --datasets iphone,nvidia,panoptic,movif --out runs/bench --report  # the tables' means
python -m scripts.benchmark --datasets movif --subset paper --out runs/bench --paper   # Kubric: only the 56 scenes
```

| table | cells (`table` in paper_main_<mesh>.json) | scenes |
|---|---|---|
| main (Table 2) | Kubric `depth_absrel`, `normal_mean_deg`, `epe`; iPhone `epe`, `aj`; iPhone, NVIDIA, Panoptic `mesh_tex_fixed` `masked` / `full` PSNR, SSIM, LPIPS | Kubric: the 56 of `kubric56.json`; iPhone: apple, block, paper-windmill, spin, teddy (full frame without paper-windmill); NVIDIA: all 7 (masked without Skating); Panoptic: all 6 |
| Texture | `mesh_tex_frame` against `mesh_tex_fixed`, the same cells | as the main table |
| Kubric | `depth_absrel`, `normal_mean_deg`, `epe`, `roughness`, one run per ablation | the 56 of `kubric56.json` |
| Panoptic controls | `mesh_tex_fixed` `full` PSNR, `roughness`, per control | all 6 |
| inputs | the mesh rows' `mesh_tex_fixed` cells; the Gaussian rows and the 12-scene iPhone tracking come from `eval/gauss.json` and `eval/mesh_live.json` (`scripts.evaluate RUN`, `RUN --mesh live`) | as the main table; iPhone tracking: the 12 scenes |

The textured mesh's cells are the variants that leave out the pixels of faces no training view sees on Kubric,
iPhone and NVIDIA (`unmasked_seen`, `masked_seen`), and every pixel on Panoptic, whose scored renders drop the faces
within 0.15 × the scene radius of the camera (the held-out cameras' dome housings). The scene sets are the ones every
row of a table shares, and `--report` averages each column over its table's set (n/N when scenes are missing).
`mesh_tex_*` are fitted on the GPU (Adam): a refit moves them by up to ~0.05 dB; the geometry, tracking and roughness
cells are deterministic.

## Protocol files

[`configs/protocols/paper/`](../configs/protocols/paper/) holds the data the paper's evaluation reads
(`dynamic_shells/eval/protocol.py`, `python -m scripts.evaluate main`): which views are rendered and scored, the
Kubric scene set, and Kubric's contact events. Plain JSON, the same files the paper's numbers were scored with.

| file | what it holds |
|---|---|
| `views/<dataset>/<scene>.json` | per view (a name and one camera per listed frame): `t`, `cam`, the source frame `name`, `split` (`train`, `test` = held out, `virtual`), `w2c` (4×4 OpenCV) and `K` (3×3, pixels) in the dataset's world, `wh`. MOVi-F: 58 scenes (the 56 below, and 5025 and 562 of the quick examples), iPhone: apple, block, paper-windmill, spin, teddy; NVIDIA: 7; Panoptic: 6 |
| `kubric56.json` | the 56 MOVi-F scenes where two objects touch and later separate (5 cm / 10 cm), which every Kubric table averages over |
| `kubric_contact.json` | the same 56 scenes with the criterion and each scene's contact events |
| `kubric_apart.json` | each object-object contact event of those scenes and the frames after the pair has separated |

The scored views are the held-out ones (`split` `test`): iPhone `test1`/`test2`, NVIDIA `test1`–`test3`, Panoptic
`cam00`, `cam10`, `cam15`, `cam30`; MOVi-F has none, so its `train` view is scored. Each view is rendered in the
dataset's own world and resolution (iPhone 1x, NVIDIA 2x, MOVi-F 256², Panoptic 640×360).

Masks: MOVi-F's foreground is its ground-truth instance segmentation (≠ 0); iPhone and NVIDIA use Shape of Motion's
`track_anything` masks, and their covisible masks on held-out views (iPhone also the RGBA alpha); Panoptic's training
cameras use the dataset's segs, its held-out cameras the visual hull of the 27 training segs, which
`python -m scripts.data.panoptic_masks SCENE` makes (no reconstruction involved; see its docstring).

## Other paper evaluations

Each runs on trained runs, `python -m scripts.evaluate <table> RUN [RUN ...] [--table ROW.json]` (`tets`: one RUN,
no `--table`): it writes
`RUN/eval/paper_<table>_*.json` per run, and `--table` the means over the runs (one run per scene). Every
module's docstring states its exact rules.

| paper table | command | runs |
|---|---|---|
| Kubric ablations, flat / inverted tets | `tets RUN` (the shells of the run's final state) | each ablation's `movif` runs of the 56 contact scenes (`configs/protocols/paper/kubric56.json`) |
| Panoptic controls, flat / inverted tets | `tets RUN` (on Panoptic: the raw Gaussians' pivots, torn at κ = 1, one Delaunay per part) | each control's six runs, ours included |
| LiDAR | `lidar RUN` (the live mesh), `--mesh tqslim`, `--gaussians`, `--prior` (the input depth), `--frames DIR` (any method's meshes) | apple, block, paper-windmill, spin, teddy (whole image: all but paper-windmill) |
| Separation | `separation RUN` (whole sequence: the live mesh), `separation RUN --mesh causal` (causal cuts of the same run), and `separation` on a run with `--milo.tear-frames reference` (single frame); the paper's strict protocol by default (a pair counts in frames where both objects are fully in view, unsplit by an occluder, and more than 5 px apart in the image), `--protocol all` every observable frame | the 56 contact scenes; the strict table averages the 26 where some frame passes those checks, `--protocol all` the 45 where both objects of a pair stay visible after they separate |
| Separation against κ | the recipe's runs and the single-frame runs (`--milo.tear-frames reference`) retrained with κ as both the tearing tolerance and the L_edge hinge (`--milo.cluster-tolerance κ --rigidity.rigid-edge.kappa κ`), κ = 0.5, 0.75, 1.0, 1.5, 2.0: e.g. `python -m scripts.benchmark --datasets movif --subset paper --train-flag=--milo.cluster-tolerance --train-flag=0.5 --train-flag=--rigidity.rigid-edge.kappa --train-flag=0.5 --out runs/kappa_0.5` (single frame: add `--train-flag=--milo.tear-frames --train-flag=reference`), then `separation` on its runs | the 56 contact scenes |
| Main table, Kubric Chamfer | `chamfer RUN --gso DIR --fetch` (the live mesh; `--mesh tqslim` the post-processed one; `chamfer DIR --scenes ROOT --gso DIR` any method's meshes; `--fetch` downloads the Google Scanned Objects meshes once) | the 56 contact scenes |
| Carried TSDF | `carried RUN` (AJ, Flipping, Flipped of the frame-0 TSDF carried by the run's Gaussians), `carried RUN --tsdf-from OTHER` (swapped), `carried RUN --mesh live` (Flipped of our mesh) | the recipe's runs and runs with our renderer and none of our terms (12 iPhone scenes; Kubric for EPE) |

Through time (the Panoptic flipping table): for each sequence of the table, the share of foreground faces whose
normal reverses between two consecutive frames at least once, `temporal.flip_once_pct` of each run's
`eval/mesh_live.json` (`python -m scripts.evaluate RUN --mesh live`); its mesh PSNR row is the same file's
`appearance.eval.psnr` (held-out views, full images). The three columns are fits of every frame from one tracker
trained without our losses: our per-frame losses alone (the inversion, volume, temporal ARAP and edge terms off),
plus the edge term, and the method, on juggle and basketball.

Static scenes (the supplementary's Tanks and Temples and Mip-NeRF 360 table): scored with public evaluations,
unchanged, which this repository does not copy: the Tanks and Temples F-score with
[Gaussian Wrapping](https://github.com/diego1401/GaussianWrapping)'s
[TNTUniScanEvals](https://github.com/diego1401/TNTUniScanEvals) (`uniform_sampling_eval.py`, and
`virtual_scan_sampling_eval.py` for the virtual-scan F-score, against the official scans and alignments), the
Mip-NeRF 360 mesh PSNR with [MILo](https://github.com/Anttwo/MILo)'s mesh novel-view protocol (a TensoRF colour field
fitted to the mesh on the training views, every eighth view held out).
