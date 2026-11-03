# Installation details

The full install, what the install scripts do, and the pinned upstreams with our patches to them. Back to the
[README](../README.md#installation).

## Linux

```bash
git clone https://github.com/facebookresearch/dynamic-shells.git && cd dynamic-shells
git submodule update --init third_party/shape-of-motion third_party/gaussian-wrapping
git -C third_party/gaussian-wrapping -c url.https://github.com/.insteadOf=git@github.com: \
    submodule update --init submodules/nvdiffrast submodules/Geometry-Grounded-Gaussian-Splatting  # not --recursive
git submodule update --init third_party/dynamic-3d-gaussians third_party/diff-gaussian-rasterization-w-depth

python3 -m venv .venv && source .venv/bin/activate  # Python 3.10 or newer
pip install torch==2.8.0+cu128 torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-linux-cu128.txt
bash scripts/install.sh  # on a GPU machine, with nvcc (CUDA 12.6 or newer; 12.8 for RTX 50-series) and rsync
```

The last `git submodule` line is for Dynamic 3D Gaussians only: a tree without its two submodules installs with a
warning and runs Shape of Motion alone. One without Shape of Motion's submodule fails. Gaussian Wrapping lists
nvdiffrast by its SSH URL; the `-c url...` option fetches it over HTTPS instead.

- **Several GPU types**: the CUDA extensions are built for the GPU of the machine that builds them. For a cluster
  with several, set the architectures first, e.g. `export TORCH_CUDA_ARCH_LIST="8.0;9.0"` (A100 and H100/H200).
- **Machines without internet**: the install scripts download the evaluation's LPIPS weights
  (`alexnet-owt-7be5be79.pth`, `vgg16-397923af.pth` and LPIPS's `vgg.pth`) into torch's cache,
  `$TORCH_HOME/hub/checkpoints` (by default `~/.cache/torch/hub/checkpoints`); where they cannot, copy the three
  files there from a machine with internet. Frame 0's tetrahedralization downloads pybind11 while it builds: offline,
  pass a checkout of pybind11 v2.9.2 from GitHub (not the PyPI archive, which has no CMake files) with
  `CMAKE_ARGS=-DFETCHCONTENT_SOURCE_DIR_PYBIND11=<that checkout>`, and CGAL and GMP with
  `CMAKE_PREFIX_PATH=<their prefix>`; the built library links them from there.

## Windows

With Visual Studio Build Tools (C++ workload), the CUDA 12.9 toolkit and, for Panoptic frame 0, CGAL and GMP (in a
conda environment `install.ps1` installs them from conda-forge; otherwise `CMAKE_PREFIX_PATH`), the last four lines
are, in PowerShell:

```powershell
py -3.12 -m venv .venv; .venv\Scripts\Activate.ps1
pip install torch==2.8.0+cu129 torchvision==0.23.0+cu129 --index-url https://download.pytorch.org/whl/cu129
pip install -r requirements-linux-cu128.txt
powershell -ExecutionPolicy Bypass -File scripts\install.ps1
```

Linux and Windows run from the same tree. `scripts/install.ps1` mirrors `scripts/install.sh` step for step. The
Dynamic 3D Gaussians rasterizer has been built with GCC 11 only; graphdeco-style rasterizers usually need an added
`#include <cstdint>` under MSVC or GCC 13 and newer.

## What the install scripts do

Both scripts:

1. apply our patches to Shape of Motion and Dynamic 3D Gaussians;
2. build, in `.build/`: gsplat 1.5.3; our τ-isosurface rasterizer, which is Gaussian Wrapping's
   `diff-gaussian-rasterization_ours` with `gw-ours-stochastic.patch` (installed as
   `diff_gaussian_rasterization_ours_stochastic`); patched nvdiffrast; and Dynamic 3D Gaussians' rasterizer
   (`diff_gaussian_rasterization`);
3. download the pretrained weights the evaluation's perceptual metric (LPIPS) loads, into torch's cache (no weights
   are stored in this repository);
4. install this package in editable mode.

`--patches` (`-Patches` on Windows) applies the upstream patches only, and is idempotent; `--extensions`
(`-Extensions`) builds everything but leaves the editable install out, for a venv that several code trees share.
`GSPLAT_SRC` (a pip requirement), `GW_SRC` (a Gaussian Wrapping checkout), `NVDR_SRC` and `D3DGS_RASTER_SRC` (package
directories) point the builds at other sources.

Only an editable install runs: `som_wrapper` and `d3dgs_wrapper` load their upstream from this checkout's
`third_party/`, which a wheel does not carry. After a pull that adds a top-level package, re-run `pip install -e .`
(or the install script).

## Pinned upstreams and our patches

The upstreams are pinned submodules: Shape of Motion at `579753e`, Gaussian Wrapping at `f443b28` (its public code
release, with nvdiffrast at `729261d`), Dynamic 3D Gaussians at `7dbbd4d` and its rasterizer,
diff-gaussian-rasterization-w-depth, at `cb65e4b`. We commit nothing to them: Shape of Motion's and Dynamic 3D
Gaussians' patches are applied to their working trees, Gaussian Wrapping's to copies in `.build/`.

| patch | applies to | why |
|---|---|---|
| `shape-of-motion-0001-env-compat` | Shape of Motion | cupy/cuML optional (numpy/sklearn fallback); gsplat ≥ 1.5 radii |
| `shape-of-motion-0002-hooks` | Shape of Motion | the seams our modules hook into; inert when every flag is off |
| `shape-of-motion-0003-znear` | Shape of Motion | `znear = max(znear, 1e-6)`: the validator hits depth 0 |
| `shape-of-motion-0004-empty-mask-arc` | Shape of Motion | `mPSNR`/`mLPIPS` skip frames with an empty mask (else NaN); the arc trajectory orbits `lookat`, not the origin |
| `gw-ours-stochastic` | Gaussian Wrapping's `_ours` rasterizer | our τ-isosurface rasterizer: the depth of any transmittance isosurface T = τ, per pixel for the isosurface loss, and each Gaussian's transmittance contribution for pruning |
| `gw-ours-backward-nan-guards` | the same, after it | a finite backward for inf/NaN scale gradients |
| `gw-nvdiffrast-blackwell-atomics-v033` | nvdiffrast | on sm_120 the gradients are otherwise ~32× too small |
| `gw-frame0`, `gw-ours-frame0`, `gw-simple-knn-frame0`, `gw-sof-frame0` | Gaussian Wrapping's package, its `_ours` and `_sof` rasterizers, simple-knn | Panoptic frame 0: the method's recipe on Gaussian Wrapping's training ([docs/data/panoptic.md](data/panoptic.md)) |
| `gw-tetra-frame0` | Tetra-NeRF's `tetra_triangulation` (in Gaussian Wrapping) | builds against any torch: torch's C++ ABI, the CUDA headers |
| `gw-radegs-frame0` | Gaussian Wrapping's RaDe-GS rasterizer | installed as `diff_gaussian_rasterization_radegs`: Dynamic 3D Gaussians' rasterizer has its name |
| `dynamic-3d-gaussians-0001-seams` | Dynamic 3D Gaussians | data and output roots as module globals, one render hook for their three rasterizer calls, dataset entries that carry `k`, `w2c` and `t`, open3d optional (an sklearn kNN, bitwise equal on juggle); inert unset |

Two small CUDA pieces are compiled on the first training run, on the machine that runs it (it needs `nvcc` and
`ninja`, which the requirements install): nvdiffrast's plugin, whose patch needs `-DNVDR_NO_COALESCED_ATOMICS`
(`dynamic_shells/milo/raster.py` sets it; torch's build cache ignores that define, so the install scripts clear
any plugin built earlier), and a 3×3 SVD kernel (`dynamic_shells/milo/svd3.py`, which falls back to
`torch.linalg.svd` if it cannot build).
