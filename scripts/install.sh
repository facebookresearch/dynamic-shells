#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Finish an install in the active venv (torch and requirements-linux-cu128.txt in it) on a GPU host:
# apply our patches to third_party/shape-of-motion and third_party/dynamic-3d-gaussians, then build
# gsplat 1.5.3, our tau-isosurface rasterizer (Gaussian Wrapping's `_ours` rasterizer with
# gw-ours-stochastic.patch), patched nvdiffrast, and a
# copy of D3DGS's rasterizer (diff-gaussian-rasterization-w-depth, as `diff_gaussian_rasterization`), in
# .build/; the submodules stay at their pins. From the code root:
#   bash scripts/install.sh              everything
#   bash scripts/install.sh --patches    the upstream patches only (idempotent)
#   bash scripts/install.sh --extensions without the editable install (a venv shared by code trees)
# Env: GSPLAT_SRC (default gsplat==1.5.3 from PyPI, built from source), GW_SRC, NVDR_SRC, D3DGS_RASTER_SRC.
# A tree without the D3DGS submodules installs with a warning (SoM only); one without SoM's fails.
set -euo pipefail
case ${1:-} in "" | --patches | --extensions) ;;
  *) echo "usage: bash scripts/install.sh [--patches | --extensions]" >&2; exit 2 ;; esac
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
P=$ROOT/third_party/patches
# Inside another repo a plain `git apply` resolves paths from that repo's root and silently skips
# every file; GIT_DIR=/dev/null patches relative to the cwd.
for up in shape-of-motion dynamic-3d-gaussians; do
  if [ -z "$(ls -A "$ROOT/third_party/$up" 2>/dev/null)" ]; then
    [ $up = dynamic-3d-gaussians ] ||
      { echo "install.sh: no third_party/$up; git submodule update --init third_party/$up" >&2; exit 1; }
    echo "install.sh: warning: no third_party/$up, so no D3DGS (git submodule update --init third_party/$up)" >&2
    continue
  fi
  for f in "$P/$up"-*.patch; do
    (cd "$ROOT/third_party/$up" &&
      { GIT_DIR=/dev/null git apply --check -R "$f" 2>/dev/null || GIT_DIR=/dev/null git apply "$f"; }) ||
      { echo "install.sh: $f does not apply" >&2; exit 1; }
  done
done
[ "${1:-}" = --patches ] && exit 0

GW=${GW_SRC:-$ROOT/third_party/gaussian-wrapping}/submodules
[ -f "$GW/../gaussian_wrapping/train.py" ] || { echo "install.sh: no $GW/../gaussian_wrapping;" \
  "git submodule update --init third_party/gaussian-wrapping" >&2; exit 1; }
OS=$GW/diff-gaussian-rasterization_ours NV=${NVDR_SRC:-$GW/nvdiffrast}
DR=${D3DGS_RASTER_SRC:-$ROOT/third_party/diff-gaussian-rasterization-w-depth}
[ -f "$OS/setup.py" ] || { echo "install.sh: no $OS;" \
  "git submodule update --init third_party/gaussian-wrapping" >&2; exit 1; }
[ -f "$NV/setup.py" ] || { echo "install.sh: no $NV; git -C third_party/gaussian-wrapping -c" \
  "url.https://github.com/.insteadOf=git@github.com: submodule update --init submodules/nvdiffrast" >&2; exit 1; }
D3=1
[ -f "$DR/setup.py" ] || { D3=; echo "install.sh: warning: no $DR, so no D3DGS rasterizer" \
  "(git submodule update --init third_party/diff-gaussian-rasterization-w-depth)" >&2; }
python -c 'import torch; assert torch.cuda.is_available(), "install.sh needs a GPU"'
python -c 'import torch, gsplat.csrc' 2>/dev/null ||
  python -m pip install --no-build-isolation --no-binary=gsplat "${GSPLAT_SRC:-gsplat==1.5.3}"
install_copy() {  # DIR SRC [PATCH]: pip-install a copy of SRC, patched, from .build/DIR
  mkdir -p "$ROOT/.build"
  rsync -a --delete --delete-excluded --exclude build --exclude .git --exclude '*.egg-info' "$2/" "$ROOT/.build/$1/"
  [ -z "${3:-}" ] || (cd "$ROOT/.build/$1" && for p in "${@:3}"; do GIT_DIR=/dev/null git apply "$p" || exit 1; done)
  python -m pip install --no-build-isolation --no-deps --force-reinstall "$ROOT/.build/$1"
}
# Our tau-isosurface rasterizer: Gaussian Wrapping's `_ours` rasterizer with our patch, as diff_gaussian_rasterization_ours_stochastic.
install_copy gw-ours "$OS" "$P/gw-ours-stochastic.patch" "$P/gw-ours-backward-nan-guards.patch"
install_copy gw-nvdiffrast "$NV" "$P/gw-nvdiffrast-blackwell-atomics-v033.patch"
[ -z "$D3" ] || install_copy d3dgs-rasterizer "$DR"  # unpatched; glm is vendored in it
python -c 'import torch, diff_gaussian_rasterization_ours_stochastic as m; print("ours", m.__file__)'
[ -z "$D3" ] || python -c 'import torch, diff_gaussian_rasterization as m; print("d3dgs rasterizer", m.__file__)'
# Panoptic frame 0 (scripts/frame0.py) trains Gaussian Wrapping in this environment: its package with gw-frame0.patch
# in .build/gw-frame0/, and the extensions it imports, each from a patched copy in .build/ (the submodules stay at
# their pins). RaDe-GS's rasterizer is installed as diff_gaussian_rasterization_radegs (D3DGS's has its name).
NCC=$GW/Geometry-Grounded-Gaussian-Splatting/submodules/warp-patch-ncc
[ -f "$NCC/setup.py" ] || { echo "install.sh: no $NCC; git -C third_party/gaussian-wrapping submodule update" \
  "--init submodules/Geometry-Grounded-Gaussian-Splatting (not --recursive)" >&2; exit 1; }
mkdir -p "$ROOT/.build/gw-frame0"
rsync -a --delete --exclude __pycache__ "$GW/../gaussian_wrapping/" "$ROOT/.build/gw-frame0/gaussian_wrapping/"
(cd "$ROOT/.build/gw-frame0" && GIT_DIR=/dev/null git apply "$P/gw-frame0.patch") ||
  { echo "install.sh: gw-frame0.patch does not apply" >&2; exit 1; }
install_copy gw-frame0-ours "$GW/diff-gaussian-rasterization_ours" "$P/gw-ours-frame0.patch"
install_copy gw-frame0-radegs "$GW/diff-gaussian-rasterization" "$P/gw-radegs-frame0.patch"
install_copy gw-frame0-ms "$GW/diff-gaussian-rasterization_ms"
install_copy gw-frame0-sof "$GW/diff-gaussian-rasterization_sof" "$P/gw-sof-frame0.patch"
install_copy gw-frame0-knn "$GW/simple-knn" "$P/gw-simple-knn-frame0.patch"
install_copy gw-frame0-fused-ssim "$GW/fused-ssim"
install_copy gw-frame0-ncc "$NCC"
# Frame 0's mesh in the loop: Tetra-NeRF's tetra_triangulation (tetranerf), a CMake build against CGAL and GMP. In a
# conda environment without them, they are installed there from conda-forge, as Gaussian Wrapping's install.py does.
T=$ROOT/.build/gw-frame0-tetra
rsync -a --delete --exclude build --exclude .git --exclude '*.egg-info' "$GW/tetra_triangulation/" "$T/"
(cd "$T" && GIT_DIR=/dev/null git apply "$P/gw-tetra-frame0.patch") ||
  { echo "install.sh: gw-tetra-frame0.patch does not apply" >&2; exit 1; }
# Its CMake finds torch's and the environment's packages; it downloads pybind11 (offline: CMAKE_ARGS=
# -DFETCHCONTENT_SOURCE_DIR_PYBIND11=<a pybind11 source tree>).
tetra_cmake() {
  local prefix; prefix="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
  [ -z "${CMAKE_PREFIX_PATH:-}" ] || prefix="$prefix;${CMAKE_PREFIX_PATH//:/;}"
  [ -z "${CONDA_PREFIX:-}" ] || prefix="$prefix;$CONDA_PREFIX"
  # shellcheck disable=SC2086  # CMAKE_ARGS: extra cmake arguments, split on spaces
  command -v cmake > /dev/null && (cd "$T" && cmake . -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_PREFIX_PATH="$prefix" \
    ${CMAKE_ARGS:-} > cmake.log 2>&1)
}
if ! tetra_cmake; then
  command -v cmake > /dev/null && ! grep -q -i -E "cgal|gmp" "$T/cmake.log" &&
    { echo "install.sh: tetra_triangulation's cmake failed; see $T/cmake.log" >&2; exit 1; }
  [ -n "${CONDA_PREFIX:-}" ] && command -v conda > /dev/null || { echo "install.sh: tetra_triangulation needs cmake," \
    "CGAL and GMP: install them (in a conda environment this script does: conda install -c conda-forge cmake gmp" \
    "cgal; else e.g. apt install cmake libcgal-dev libgmp-dev, or CMAKE_PREFIX_PATH=<their prefix>), then rerun." \
    "cmake said: $T/cmake.log" >&2; exit 1; }
  conda install -y -c conda-forge cmake gmp cgal
  tetra_cmake || { echo "install.sh: tetra_triangulation's cmake failed; see $T/cmake.log" >&2; exit 1; }
fi
(cd "$T" && make -j"$(nproc)" > make.log 2>&1) ||
  { echo "install.sh: tetra_triangulation's build failed; see $T/make.log" >&2; exit 1; }
python -m pip install --no-build-isolation --no-deps -e "$T"
python -c 'import importlib
for m in ("diff_gaussian_rasterization_ours", "diff_gaussian_rasterization_radegs",
          "diff_gaussian_rasterization_ms", "diff_gaussian_rasterization_sof", "simple_knn._C", "fused_ssim",
          "warp_patch_ncc", "tetranerf.utils.extension"):
    importlib.import_module(m)
print("frame 0 extensions: ok")'
# pip only copies nvdiffrast's sources; its plugin is JIT-built on first use, and torch's cache key
# ignores NVCC_APPEND_FLAGS, so drop any plugin built without `milo/raster.py`'s define. Moved aside
# first: the cache is per user, and on NFS a plugin that a running job has loaded cannot be deleted yet.
J=$(python -c 'from torch.utils.cpp_extension import _get_build_directory as d
print(d("nvdiffrast_plugin", False))')
[ ! -e "$J" ] || mv "$J" "$J.stale.$$"
rm -rf "$J".stale.* 2> /dev/null || true
# The evaluation's perceptual metric (LPIPS) loads pretrained weights from torch's cache, downloading them on first
# use: fetched now, so that later runs need no internet (a machine without it: copy the three files there).
python - <<'PY' || echo "install.sh: warning: could not download the LPIPS weights" \
  "(alexnet-owt-7be5be79.pth, vgg16-397923af.pth, vgg.pth); copy them into" \
  "$(python -c 'import torch; print(torch.hub.get_dir())')/checkpoints" >&2
import sys, torch, torchvision
try:
    torchvision.models.alexnet(weights=torchvision.models.AlexNet_Weights.IMAGENET1K_V1)
    torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1)
    torch.hub.load_state_dict_from_url(
        "https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth",
        map_location="cpu")
except Exception as e:  # offline: the warning below says what to do
    sys.exit(f"({type(e).__name__})")
print("LPIPS weights in", torch.hub.get_dir())
PY
[ "${1:-}" = --extensions ] && exit 0
python -m pip install --no-deps -e "$ROOT"
