# Data

Where each dataset comes from, the files a scene needs, and how to prepare a new video. Back to the
[README](../README.md#data). We host no data: every page below links the public source and says how to rebuild what
we derived from it.

Scenes live under the data root, `data/` in this repository or the directory `$DS_DATA` names.
[`configs/datasets.yaml`](../configs/datasets.yaml) lists, per dataset, its folder under the root, its scenes, seeds
and evaluation protocol; `scripts.train --dataset D --scene S` reads `<root>/<folder>/S`, and `--data-dir DIR`
trains any other scene. A run names its dataset and its data is checked against it, never detected. The evaluation's
protocol files (scored views, scene sets) are in [`configs/protocols/paper/`](../configs/protocols/paper/)
([reproduce.md](reproduce.md#protocol-files)).

| dataset | folder | source | page |
|---|---|---|---|
| iPhone (DyCheck), 12 scenes | `iphone/` | Shape of Motion's preprocessed data, as distributed | [iphone_nvidia.md](data/iphone_nvidia.md) |
| NVIDIA Dynamic Scenes, 7 scenes | `nvidia/` | Shape of Motion's preprocessed data, as distributed | [iphone_nvidia.md](data/iphone_nvidia.md) |
| CMU Panoptic, 6 sequences | `panoptic/`, `panoptic-frame0/` | Dynamic 3D Gaussians' data; held-out masks by `scripts.data.panoptic_masks`, frame 0 by `scripts.frame0` | [panoptic.md](data/panoptic.md) |
| Kubric MOVi-F (movif-bench v1) | `movif/`, `movif-bench/` | Kubric's public MOVi-F, converted by `scripts.data.kubric_benchmark` | [kubric.md](data/kubric.md) |

The static scenes of the supplementary material (Tanks and Temples, Mip-NeRF 360) are trained and evaluated with
[Gaussian Wrapping](https://github.com/diego1401/GaussianWrapping)'s own data loaders and evaluation
([reproduce.md](reproduce.md#other-paper-evaluations)).

## Your own video

Preprocess it exactly as Shape of Motion does
([`preproc/README.md`](https://github.com/vye16/shape-of-motion/blob/579753e1c7ba96f60cd7690e5b835627bd1935e9/preproc/README.md): masks,
monocular depth, camera poses, 2D tracks) and train it with `--dataset custom --data-dir DIR --data.camera-type
droid_recon` (the DROID-SLAM cameras its preprocessing writes; MegaSaM cameras: `--data.camera-type megasam`).
`davis` also loads.
