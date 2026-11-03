<div align="center">

# Dynamic Shells

**Surface reconstruction of dynamic scenes from a single video or a multi-view capture**

<img src="docs/hero.webp" width="85%" alt="spin (one video): the input video, our mesh with a log map painted once at the first frame, and our mesh normals, over the whole sequence">

<sub>One video (iPhone <i>spin</i>): the input, our mesh with a pattern painted once at the first frame and carried by
its faces, and our mesh normals.</sub>

</div>

<br>

Dynamic Shells reconstructs a dynamic scene as **one mesh with the same faces at every frame**, torn into separate
pieces wherever the scene comes apart. It runs on top of [Shape of Motion](https://github.com/vye16/shape-of-motion)
for a single video and of [Dynamic 3D Gaussians](https://github.com/JonathonLuiten/Dynamic3DGaussians) for a
multi-view capture.

<img src="docs/teaser.jpg" width="100%" alt="Mochi and paper-windmill (one video each) and juggle (27 cameras) at three times: dense correspondence, mesh clusters, mesh normals, textured mesh, mesh tracks and the mesh wireframe">

<sub><i>mochi-high-five</i> and <i>paper-windmill</i> (iPhone, one video each) and <i>juggle</i> (Panoptic, 27
cameras) at three times t<sub>1</sub>–t<sub>3</sub>. At t<sub>1</sub> and t<sub>2</sub> each panel splits two renders
of the same mesh: the dense correspondence (a log map around a point on each object, painted at t<sub>1</sub> and
carried by the faces) or the mesh clusters, next to the mesh normals or the textured mesh; t<sub>3</sub> shows the
paths of its vertices. The inset is juggle's mesh wireframe.</sub>

<details>
<summary>How it works</summary>

<br>

A τ-isosurface renderer and an isosurface loss thin the Gaussians of the input method into shells, and a mesh trains
in the loop with them. The mesh is triangulated per component: each rebuild keeps the surface whose edges never
stretch past κ times their pivots' scales in any frame, so no face joins two parts that move apart, such as a block
and the arms that carry it. Near the end of training the shells freeze, so the final mesh is one topology posed to
every frame.

[docs/method.md](docs/method.md) lists every term with its weight and flag.

</details>

## Installation

Linux, an NVIDIA GPU, CUDA 12.6 or newer (12.8 or newer for RTX 50-series), Python 3.10 or newer. Run every
command from the repository root.

```bash
git clone https://github.com/facebookresearch/dynamic-shells.git && cd dynamic-shells
git submodule update --init third_party/shape-of-motion third_party/gaussian-wrapping \
    third_party/dynamic-3d-gaussians third_party/diff-gaussian-rasterization-w-depth
git -C third_party/gaussian-wrapping -c url.https://github.com/.insteadOf=git@github.com: \
    submodule update --init submodules/nvdiffrast submodules/Geometry-Grounded-Gaussian-Splatting

python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.8.0+cu128 torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-linux-cu128.txt
bash scripts/install.sh
```

The upstreams and packages this installs keep their own licenses, and several allow non-commercial use only: the
Gaussian-Splatting License (Gaussian Wrapping's and Dynamic 3D Gaussians' rasterizers, Dynamic 3D Gaussians'
`external.py`) and nvdiffrast's NVIDIA Source Code License. [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists
each with its license.

<details>
<summary>Windows, what the install does, checking it</summary>

<br>

- **What `install.sh` does** (run it on the GPU machine, with `nvcc` and `rsync`): it applies our patches to the
  upstreams, builds the CUDA extensions (gsplat, our τ-isosurface rasterizer, nvdiffrast, Dynamic 3D Gaussians'
  rasterizer, and Gaussian Wrapping's for Panoptic frame 0) and installs this repository in editable mode. Initialize
  only the two Gaussian Wrapping submodules above, not `--recursive`.
- **CGAL and GMP**: frame 0's tetrahedralization (Tetra-NeRF's) is built against them. In a conda environment
  `install.sh` (`install.ps1` on Windows) installs them from conda-forge; otherwise install them first (e.g. `apt
  install cmake libcgal-dev libgmp-dev`) or point `CMAKE_PREFIX_PATH` at them.
- **Windows**: install torch's `cu129` wheels, then `powershell -ExecutionPolicy Bypass -File scripts\install.ps1`.
- **Check the install** with a dataset's smoke test, the whole chain on one scene with a short schedule:
  `python -m scripts.benchmark --datasets iphone --smoke --out runs/smoke`.

[docs/install.md](docs/install.md) has the pinned upstreams, our patches to them and the details.

</details>

## Data

Put the datasets under `data/` (or point `$DS_DATA` to them). [docs/data.md](docs/data.md) has the download links
and how to prepare your own video.

<details>
<summary>Layout</summary>

<br>

```
data/iphone/<scene>/          Shape of Motion's preprocessed DyCheck iPhone scenes
data/nvidia/<scene>/          Shape of Motion's preprocessed NVIDIA scenes
data/panoptic/<scene>/        CMU Panoptic in Dynamic 3D Gaussians' layout (their data.zip)
data/panoptic-frame0/<scene>/ Gaussian Wrapping's fit of each Panoptic scene's frame 0 (docs/data/panoptic.md)
data/movif/{depth_da1,depth_gt}/<scene>/, data/movif-bench/v1/   Kubric MOVi-F and its ground truth
```

[`configs/datasets.yaml`](configs/datasets.yaml) lists each dataset's scenes and evaluation protocol.

</details>

## Usage

One video, from training to the final textured mesh:

```bash
python -m scripts.train --upstream som --dataset iphone --scene spin --work-dir runs/spin --stage all
python -m scripts.extract runs/spin tqslim     # the post-processed mesh (same faces at every frame)
python -m scripts.texture runs/spin tqslim     # its UV texture
python -m scripts.evaluate runs/spin --mesh tqslim
```

<details>
<summary>Multi-view capture</summary>

<br>

The tracker starts from Gaussian Wrapping's fit of frame 0, which it makes on first use (about 45 min a scene on an
A100; [docs/data/panoptic.md](docs/data/panoptic.md)), fits the sequence frame by frame, then the fit trains every
frame jointly:

```bash
python -m scripts.train --upstream d3dgs --dataset panoptic --scene juggle --work-dir runs/juggle-tracker --stage init
python -m scripts.train --upstream d3dgs --dataset panoptic --scene juggle --work-dir runs/juggle \
    --stage fit --init runs/juggle-tracker
python -m scripts.extract runs/juggle tqslim && python -m scripts.texture runs/juggle tqslim
```

</details>

<details>
<summary>All entry points</summary>

<br>

Each script runs as `python -m scripts.<name>`; after training they take the run directory `RUN`. `--help` lists
the options, [docs/code.md](docs/code.md) what each writes.

| script | what it does |
| --- | --- |
| `train` | trains a scene: Shape of Motion `--stage all`; Dynamic 3D Gaussians `--stage init` (tracker), then `--stage fit` |
| `evaluate` | scores a run: its Gaussians (novel views, tracking), a mesh with `--mesh NAME`, or a paper table's evaluation: `evaluate main\|tets\|lidar\|separation\|carried RUN` ([docs/reproduce.md](docs/reproduce.md)) |
| `extract` | makes a mesh from the run: `tqslim` is the post-processed mesh; `live` is training's own |
| `texture` | fits a mesh's colours to the training views (a UV texture for the post-processed mesh) |
| `render` | renders the Gaussians along a camera path |
| `benchmark` | runs whole datasets and tabulates the scores |
| `frame0` | fits a Panoptic scene's frame 0 with Gaussian Wrapping, where the tracker starts |

The method's settings are one file, [`configs/recipe.yaml`](configs/recipe.yaml); flags on the command line change
them (an ablation is the recipe plus its flags), `--dry-run` prints the settings without training, and rerunning a
command resumes the run.

</details>

<details>
<summary>GPU memory</summary>

<br>

The paper's numbers come from 80 GB GPUs (A100); the two largest iPhone scenes needed more (H200, 141 GB). Memory
grows with the number of Gaussians: Kubric, NVIDIA and the Panoptic fits stay under about 15 GB, but the largest
iPhone scenes grow to 3–4M Gaussians.

**Smaller GPUs (e.g. a 24 GB RTX 4090).** These settings are not the paper's:

- `--core.trainer.low-memory` recomputes the mesh terms and the render passes in the backward pass instead of storing
  them: the same losses, about 1.5× slower. With it, Kubric, NVIDIA, Panoptic and most iPhone scenes fit in 24 GB.
- `--particle-control.cap.max-gaussians 1200000` also stops densification at 1.2M Gaussians, for the largest iPhone
  scenes (apple, backpack, creeper, paper-windmill, teddy): with both flags and every term on, PyTorch holds
  at most 20 GiB on them. **Results on a scene that reaches the cap differ from the paper's.**
- These five scenes take one to two days on an A100 with the paper's settings, and about 1.5× that with these.

</details>

## Benchmarks

```bash
python -m scripts.benchmark --datasets iphone,nvidia,panoptic,movif --out runs/bench --gpus 0,1,2,3
python -m scripts.benchmark --datasets iphone,nvidia,panoptic,movif --out runs/bench --report
```

The first command runs every scene through the whole chain, one run per GPU, and resumes where it stopped if
rerun; the second writes `runs/bench/report.csv` and prints each dataset's mean scores.

<details>
<summary>Clusters, ablations, run times</summary>

<br>

- **On a cluster**, run one job per scene: `--list` numbers the runs, `--task-index I` runs run I. With Slurm:
  ```bash
  N=$(python -m scripts.benchmark --datasets iphone --out runs/bench --list | wc -l)
  sbatch --array=0-$((N - 1)) --gpus=1 --time=24:00:00 \
      --wrap "python -m scripts.benchmark --datasets iphone --out runs/bench --task-index \$SLURM_ARRAY_TASK_ID"
  ```
- **Ablations**: the recipe plus their flags, each token a `--train-flag`, e.g. the edge term off:
  `--train-flag=--rigidity.rigid-edge.w --train-flag=0 --out runs/no_edge`. Fewer scenes: `--scenes A,B` or
  a subset of `configs/datasets.yaml` (`--subset quick`, `fast`); `--datasets movif --subset paper` is the main
  table's 56 Kubric scenes.
- **Run times** on an A100: 3–6 h per NVIDIA scene, ~10 h per iPhone scene, ~45 min per MOVi-F scene, ~1 day per
  Panoptic scene (tracker ~20 h, fit ~1.5 h).

[docs/reproduce.md](docs/reproduce.md) maps each table of the paper to its commands.

</details>

## Citation

Please cite our paper (BibTeX on publication) and the works this code builds on.

<details>
<summary>BibTeX of Shape of Motion, Dynamic 3D Gaussians, Gaussian Wrapping and MILo</summary>

<br>

```bibtex
@inproceedings{som2024,
  title     = {{Shape of Motion: 4D Reconstruction from a Single Video}},
  author    = {Wang, Qianqian and Ye, Vickie and Gao, Hang and Zeng, Weijia and Austin, Jake and Li, Zhengqi and Kanazawa, Angjoo},
  booktitle = {International Conference on Computer Vision (ICCV)},
  year      = {2025}
}

@inproceedings{luiten2023dynamic,
  title     = {{Dynamic 3D Gaussians: Tracking by Persistent Dynamic View Synthesis}},
  author    = {Luiten, Jonathon and Kopanas, Georgios and Leibe, Bastian and Ramanan, Deva},
  booktitle = {3DV},
  year      = {2024}
}

@inproceedings{gomez2026blobs,
  title        = {{From Blobs to Spokes: High-Fidelity Surface Reconstruction via Oriented Gaussians}},
  author       = {Gomez, Diego and Gu{\'e}don, Antoine and Maruani, Nissim and Gong, Bingchen and Ovsjanikov, Maks},
  booktitle    = {European Conference on Computer Vision},
  pages        = {54--72},
  year         = {2026},
  organization = {Springer}
}

@article{guedon2025milo,
  title     = {{MILo: Mesh-In-the-Loop Gaussian Splatting for Detailed and Efficient Surface Reconstruction}},
  author    = {Gu{\'e}don, Antoine and Gomez, Diego and Maruani, Nissim and Gong, Bingchen and Drettakis, George and Ovsjanikov, Maks},
  journal   = {ACM Transactions on Graphics},
  volume    = {44},
  number    = {6},
  year      = {2025},
  doi       = {10.1145/3763339}
}
```

</details>

## Acknowledgements and license

We thank the authors of [Shape of Motion](https://github.com/vye16/shape-of-motion),
[Dynamic 3D Gaussians](https://github.com/JonathonLuiten/Dynamic3DGaussians),
[Gaussian Wrapping](https://github.com/diego1401/GaussianWrapping), [MILo](https://github.com/Anttwo/MILo),
[gsplat](https://github.com/nerfstudio-project/gsplat), [nvdiffrast](https://github.com/NVlabs/nvdiffrast) and
[xatlas](https://github.com/jpcy/xatlas). The post-processing's mesh simplification
(`dynamic_shells/post/qslim.py`) is by Zhongshi Jiang.

This code is released under the [MIT License](LICENSE). See [CONTRIBUTING.md](CONTRIBUTING.md) and our
[Code of Conduct](CODE_OF_CONDUCT.md). It runs on third-party code under its own license, pinned as submodules in
`third_party/` (our patches to them, `third_party/patches/`, stay under their licenses) or installed by pip; several
are non-commercial (the Gaussian-Splatting License of the rasterizers, nvdiffrast's NVIDIA Source Code License).
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists each, and the datasets' terms are on their pages: [iPhone and NVIDIA](docs/data/iphone_nvidia.md), [Kubric](docs/data/kubric.md),
[Panoptic](docs/data/panoptic.md).
