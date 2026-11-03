# Third-party notices

Dynamic Shells is released under the MIT License ([LICENSE](LICENSE)). It builds on the third-party code below, each
under its own license. The upstream repositories are pinned as git submodules in `third_party/` and are not copied
into this repository, except small parts adapted in our own files, which say so in their header (from Gaussian
Wrapping, MILo, Shape of Motion, NVIDIA kaolin and Kubric); `third_party/patches/` holds our changes to them as patch
files, which are applied at install time and remain under the upstream's license (for Gaussian Wrapping's rasterizers,
the Gaussian-Splatting License, copied in
[third_party/licenses/Gaussian-Splatting-License.md](third_party/licenses/Gaussian-Splatting-License.md)).

| Third-party code | Used here as | License |
| --- | --- | --- |
| [Shape of Motion](https://github.com/vye16/shape-of-motion) | submodule, `shape-of-motion-*.patch`; driven by `som_wrapper/`; a port in `shared/trimmed.py` | MIT |
| [Dynamic 3D Gaussians](https://github.com/JonathonLuiten/Dynamic3DGaussians) | submodule, `dynamic-3d-gaussians-0001-seams.patch`; driven by `d3dgs_wrapper/` | MIT, except its `external.py`: Gaussian-Splatting License |
| [diff-gaussian-rasterization-w-depth](https://github.com/JonathonLuiten/diff-gaussian-rasterization-w-depth) | submodule (D3DGS's rasterizer) | Gaussian-Splatting License |
| [Gaussian Wrapping](https://github.com/diego1401/GaussianWrapping) (built on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)) | submodule; `gw-*.patch` (our τ-isosurface rasterizer `gw-ours-stochastic.patch`, the frame-0 recipe `gw-frame0.patch`); ports in the files whose header says "Adapted from Gaussian Wrapping", and `milo/clustering.py` | Gaussian-Splatting License for its parts derived from 3D Gaussian Splatting (its CUDA rasterizers, which our patches modify); the Python code adapted in our files is rewritten and under this repository's MIT License |
| [MILo](https://github.com/Anttwo/MILo) | port of its Delaunay backend in `milo/tets.py` | Gaussian-Splatting License for its parts derived from 3D Gaussian Splatting, as its README states; the Delaunay backend is its own code |
| [nvdiffrast](https://github.com/NVlabs/nvdiffrast) | Gaussian Wrapping's submodule, `gw-nvdiffrast-blackwell-atomics-v033.patch` | NVIDIA Source Code License (1-Way Commercial): non-commercial use only |
| Gaussian Wrapping's RaDe-GS, `_ms` and `_sof` rasterizers and simple-knn | its submodules, built for Panoptic frame 0 (`gw-radegs-frame0.patch`, `gw-ours-frame0.patch`, `gw-sof-frame0.patch`, `gw-simple-knn-frame0.patch`) | Gaussian-Splatting License |
| [fused-ssim](https://github.com/rahul-goel/fused-ssim) | Gaussian Wrapping's submodule, built for Panoptic frame 0 | MIT |
| [Geometry-Grounded Gaussian Splatting](https://github.com/HKUST-SAIL/Geometry-Grounded-Gaussian-Splatting)'s warp-patch-ncc | Gaussian Wrapping's submodule, built for Panoptic frame 0 | Gaussian-Splatting License |
| [Tetra-NeRF](https://github.com/jkulhanek/tetra-nerf)'s `tetra_triangulation` | in Gaussian Wrapping's submodules, built for Panoptic frame 0's mesh in the loop (`gw-tetra-frame0.patch`); it links [CGAL](https://www.cgal.org) and GMP, which the user installs | MIT; CGAL: LGPL-3.0+ or GPL-3.0+ per package, or commercial; GMP: LGPL-3.0+ |
| [NVIDIA kaolin](https://github.com/NVIDIAGameWorks/kaolin) | marching tetrahedra in `milo/tets.py` | Apache 2.0 |
| [Kubric](https://github.com/google-research/kubric) | port of its point-tracking visibility rule in `scripts/data/_kubric_gt.py` | Apache 2.0 |
| [gsplat](https://github.com/nerfstudio-project/gsplat) | pip dependency (Shape of Motion's rasterizer) | Apache 2.0 |
| [xatlas](https://github.com/jpcy/xatlas) | pip dependency (`xatlas`, the UV atlas) | MIT |
| [embreex](https://github.com/trimesh/embreex) (Intel [Embree](https://github.com/RenderKit/embree)) | pip dependency (trimesh's ray casting in the LiDAR and separation evaluations) | BSD 2-Clause; Embree: Apache 2.0 |
| [scikit-image](https://github.com/scikit-image/scikit-image) | pip dependency (`skimage.measure.marching_cubes`, the carried TSDF evaluation) | BSD 3-Clause |

The Gaussian-Splatting License (Inria and MPII, `third_party/licenses/Gaussian-Splatting-License.md`) allows non-commercial
use only, i.e. research and evaluation. Every D3DGS run uses code under it: the tracker densifies and scores SSIM with
D3DGS's `external.py` and renders with its rasterizer, and the evaluation of a D3DGS run calls both.

The datasets are not distributed with this code; each keeps its own terms (see
[iPhone and NVIDIA](docs/data/iphone_nvidia.md), [Kubric](docs/data/kubric.md), [Panoptic](docs/data/panoptic.md)). Nor are
the two models the Kubric data preparation runs, downloaded there under their own terms:
[Depth Anything v1](https://huggingface.co/LiheYoung/depth-anything-large-hf) (ViT-L) and
[BootsTAPIR](https://github.com/google-deepmind/tapnet) ([docs/data/kubric.md](docs/data/kubric.md)).
