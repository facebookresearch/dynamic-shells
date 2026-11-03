# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Windows twin of scripts/install.sh: finish an install in the active venv (torch and
# requirements-linux-cu128.txt in it) on a GPU host. Same steps, plus the MSVC/CUDA environment
# nvcc needs (Visual Studio Build Tools with the C++ workload, and the CUDA toolkit matching
# torch). From the code root:
#   powershell -ExecutionPolicy Bypass -File scripts\install.ps1                everything
#   powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -Patches       the upstream patches only
#   powershell -ExecutionPolicy Bypass -File scripts\install.ps1 -Extensions    no editable install
# Env: GSPLAT_SRC, GW_SRC, NVDR_SRC, D3DGS_RASTER_SRC as in install.sh. As there, a tree without the
# D3DGS submodules installs with a warning (SoM only); one without SoM's fails.
param([switch]$Patches, [switch]$Extensions)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$P = Join-Path $Root 'third_party\patches'

function Check([string]$What) { if ($LASTEXITCODE -ne 0) { throw "install.ps1: $What failed" } }
function Succeeds([scriptblock]$Cmd) {
  $ErrorActionPreference = 'Continue'  # Windows PowerShell turns redirected stderr into errors
  & $Cmd 2>$null | Out-Null
  $LASTEXITCODE -eq 0
}

# core.autocrlf checks the patches out with CRLF, which corrupts their empty context lines: feed
# git an LF copy. GIT_DIR=NUL is install.sh's GIT_DIR=/dev/null (inside this repo a plain
# `git apply` resolves paths from its root and silently skips every file).
function Apply-Patch([string]$Dir, [string]$Patch, [switch]$Idempotent) {
  $lf = Join-Path $env:TEMP ('ds-' + (Split-Path -Leaf $Patch))
  [IO.File]::WriteAllText($lf, ([IO.File]::ReadAllText($Patch) -replace "`r`n", "`n"))
  Push-Location $Dir
  $env:GIT_DIR = 'NUL'
  try {
    if (-not ($Idempotent -and (Succeeds { git apply --check -R $lf }))) {
      git apply $lf; Check "applying $Patch"
    }
  } finally { Remove-Item Env:GIT_DIR; Pop-Location; Remove-Item $lf }
}

foreach ($up in 'shape-of-motion', 'dynamic-3d-gaussians') {
  $dir = Join-Path $Root "third_party\$up"
  if (-not (Test-Path $dir) -or -not (Get-ChildItem $dir)) {
    if ($up -ne 'dynamic-3d-gaussians') {
      throw "install.ps1: no third_party\$up; git submodule update --init third_party/$up" }
    Write-Warning "install.ps1: no third_party\$up, so no D3DGS (git submodule update --init third_party/$up)"
    continue
  }
  foreach ($f in Get-ChildItem (Join-Path $P "$up-*.patch")) { Apply-Patch $dir $f.FullName -Idempotent }
}
if ($Patches) { exit 0 }

$GwSrc = if ($env:GW_SRC) { $env:GW_SRC } else { Join-Path $Root 'third_party\gaussian-wrapping' }
$GW = Join-Path $GwSrc 'submodules'
$OS = Join-Path $GW 'diff-gaussian-rasterization_ours'
$NV = if ($env:NVDR_SRC) { $env:NVDR_SRC } else { Join-Path $GW 'nvdiffrast' }
$DR = if ($env:D3DGS_RASTER_SRC) { $env:D3DGS_RASTER_SRC } else { Join-Path $Root 'third_party\diff-gaussian-rasterization-w-depth' }
if (-not (Test-Path "$OS\setup.py")) {
  throw "install.ps1: no $OS; git submodule update --init third_party/gaussian-wrapping" }
if (-not (Test-Path "$NV\setup.py")) {
  throw "install.ps1: no $NV; git -C third_party/gaussian-wrapping -c url.https://github.com/.insteadOf=git@github.com: submodule update --init submodules/nvdiffrast" }
$D3 = Test-Path "$DR\setup.py"
if (-not $D3) {
  Write-Warning "install.ps1: no $DR, so no D3DGS rasterizer (git submodule update --init third_party/diff-gaussian-rasterization-w-depth)" }
$cu = python -c "import torch; assert torch.cuda.is_available(), 'install.ps1 needs a GPU'; print(torch.version.cuda)"
Check 'the torch GPU check'

# The toolchain: MSVC's environment (unless this is already a developer shell) and the CUDA
# toolkit torch was built against.
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
  $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
  $vcvars = if (Test-Path $vswhere) { & $vswhere -latest -products * -requires `
    Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -find 'VC\Auxiliary\Build\vcvars64.bat' }
  if (-not $vcvars) { throw 'install.ps1: no MSVC x64 toolset; install Visual Studio Build Tools (C++)' }
  cmd /s /c "`"$(@($vcvars)[0])`" >nul 2>&1 && set" | ForEach-Object {
    $i = $_.IndexOf('='); if ($i -gt 0) { Set-Item "Env:$($_.Substring(0, $i))" $_.Substring($i + 1) } }
}
if (-not $env:CUDA_HOME) { $env:CUDA_HOME = [Environment]::GetEnvironmentVariable('CUDA_PATH_V' + $cu.Replace('.', '_')) }
if (-not $env:CUDA_HOME) { throw "install.ps1: no CUDA $cu toolkit (torch's); install it or set CUDA_HOME" }
$env:CUDA_PATH = $env:CUDA_HOME
$env:PATH = "$env:CUDA_HOME\bin;$env:PATH"
$env:DISTUTILS_USE_SDK = '1'  # build with the MSVC environment above

if (-not (Succeeds { python -c "import torch, gsplat.csrc" })) {
  $env:WITH_SYMBOLS = '1'  # else gsplat's setup.py hands link.exe GCC's -s
  $gs = if ($env:GSPLAT_SRC) { $env:GSPLAT_SRC } else { 'gsplat==1.5.3' }
  python -m pip install --no-build-isolation --no-binary=gsplat $gs; Check 'building gsplat'
}
function Install-Copy([string]$Dir, [string]$Src, [string[]]$Patches) {  # pip-install a copy of Src, patched, from .build\Dir
  $dst = Join-Path $Root ".build\$Dir"
  if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }  # rsync --delete-excluded: no stale build/
  # A submodule's .git is a file.
  robocopy $Src $dst /E /XD build .git *.egg-info /XF .git /NFL /NDL /NJH /NJS /NP | Out-Null
  if ($LASTEXITCODE -ge 8) { throw "install.ps1: copying $Src failed" }
  foreach ($p in $Patches) { Apply-Patch $dst $p }
  python -m pip install --no-build-isolation --no-deps --force-reinstall $dst; Check "installing $Dir"
}
# Our tau-isosurface rasterizer: Gaussian Wrapping's `_ours` rasterizer with our patch, as diff_gaussian_rasterization_ours_stochastic.
Install-Copy gw-ours $OS @((Join-Path $P 'gw-ours-stochastic.patch'), (Join-Path $P 'gw-ours-backward-nan-guards.patch'))
Install-Copy gw-nvdiffrast $NV (Join-Path $P 'gw-nvdiffrast-blackwell-atomics-v033.patch')
if ($D3) { Install-Copy d3dgs-rasterizer $DR }  # unpatched; glm is vendored in it
python -c "import torch, diff_gaussian_rasterization_ours_stochastic as m; print('ours', m.__file__)"
Check 'importing ours_stochastic'
if ($D3) {
  python -c "import torch, diff_gaussian_rasterization as m; print('d3dgs rasterizer', m.__file__)"
  Check 'importing the d3dgs rasterizer'
}
# Panoptic frame 0 (scripts/frame0.py) trains Gaussian Wrapping in this environment: its package with gw-frame0.patch
# in .build\gw-frame0\, and the extensions it imports, each from a patched copy in .build\ (the submodules stay at
# their pins). RaDe-GS's rasterizer is installed as diff_gaussian_rasterization_radegs (D3DGS's has its name).
$NCC = Join-Path $GW 'Geometry-Grounded-Gaussian-Splatting\submodules\warp-patch-ncc'
if (-not (Test-Path "$NCC\setup.py")) {
  throw "install.ps1: no $NCC; git -C third_party/gaussian-wrapping submodule update --init submodules/Geometry-Grounded-Gaussian-Splatting (not --recursive)" }
$F0 = Join-Path $Root '.build\gw-frame0'
if (Test-Path $F0) { Remove-Item -Recurse -Force $F0 }
robocopy (Join-Path $GwSrc 'gaussian_wrapping') (Join-Path $F0 'gaussian_wrapping') /E /XD __pycache__ /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { throw "install.ps1: copying Gaussian Wrapping's package failed" }
Apply-Patch $F0 (Join-Path $P 'gw-frame0.patch')
Install-Copy gw-frame0-ours $OS (Join-Path $P 'gw-ours-frame0.patch')
Install-Copy gw-frame0-radegs (Join-Path $GW 'diff-gaussian-rasterization') (Join-Path $P 'gw-radegs-frame0.patch')
Install-Copy gw-frame0-ms (Join-Path $GW 'diff-gaussian-rasterization_ms')
Install-Copy gw-frame0-sof (Join-Path $GW 'diff-gaussian-rasterization_sof') (Join-Path $P 'gw-sof-frame0.patch')
Install-Copy gw-frame0-knn (Join-Path $GW 'simple-knn') (Join-Path $P 'gw-simple-knn-frame0.patch')
Install-Copy gw-frame0-fused-ssim (Join-Path $GW 'fused-ssim')
Install-Copy gw-frame0-ncc $NCC
# Frame 0's mesh in the loop: Tetra-NeRF's tetra_triangulation (tetranerf), a CMake build (Ninja, MSVC and nvcc)
# against CGAL and GMP. In a conda environment without them, they are installed there from conda-forge.
$T = Join-Path $Root '.build\gw-frame0-tetra'
if (Test-Path $T) { Remove-Item -Recurse -Force $T }
robocopy (Join-Path $GW 'tetra_triangulation') $T /E /XD build .git *.egg-info /XF .git /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { throw "install.ps1: copying tetra_triangulation failed" }
Apply-Patch $T (Join-Path $P 'gw-tetra-frame0.patch')
# Its CMake finds torch's and the environment's packages; it downloads pybind11 (offline: CMAKE_ARGS=
# -DFETCHCONTENT_SOURCE_DIR_PYBIND11=<a pybind11 source tree>).
function Tetra-Cmake {
  $prefix = @(python -c "import torch; print(torch.utils.cmake_prefix_path)")
  if ($env:CMAKE_PREFIX_PATH) { $prefix += $env:CMAKE_PREFIX_PATH.Split(';') }
  if ($env:CONDA_PREFIX) { $prefix += @((Join-Path $env:CONDA_PREFIX 'Library'), $env:CONDA_PREFIX) }
  if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) { return $false }
  $extra = if ($env:CMAKE_ARGS) { $env:CMAKE_ARGS.Split(' ') } else { @() }
  $ErrorActionPreference = 'Continue'
  # quoted: Windows PowerShell splits an unquoted -DNAME=3.5 at the dot
  cmake -S $T -B $T -G Ninja "-DCMAKE_BUILD_TYPE=Release" "-DCMAKE_POLICY_VERSION_MINIMUM=3.5" "-DCMAKE_PREFIX_PATH=$($prefix -join ';')" `
    @extra *> (Join-Path $T 'cmake.log')
  $LASTEXITCODE -eq 0
}
if (-not (Tetra-Cmake)) {
  $log = Join-Path $T 'cmake.log'
  if ((Get-Command cmake -ErrorAction SilentlyContinue) -and -not (Select-String -Path $log -Pattern 'cgal|gmp' -Quiet)) {
    throw "install.ps1: tetra_triangulation's cmake failed; see $log" }
  if (-not ($env:CONDA_PREFIX -and (Get-Command conda -ErrorAction SilentlyContinue))) {
    throw ("install.ps1: tetra_triangulation needs cmake, CGAL and GMP: install them (in a conda environment this " +
           "script does: conda install -c conda-forge cmake gmp cgal-cpp; else CMAKE_PREFIX_PATH=<their prefix>), then " +
           "rerun. cmake said: $log") }
  conda install -y -c conda-forge cmake gmp cgal-cpp; Check 'installing cmake, GMP and CGAL from conda-forge'
  if (-not (Tetra-Cmake)) { throw "install.ps1: tetra_triangulation's cmake failed; see $log" }
}
$ErrorActionPreference = 'Continue'
cmake --build $T *> (Join-Path $T 'make.log')
$ErrorActionPreference = 'Stop'
if ($LASTEXITCODE -ne 0) { throw "install.ps1: tetra_triangulation's build failed; see $T\make.log" }
python -m pip install --no-build-isolation --no-deps -e $T; Check 'installing tetranerf'
# The GMP and MPFR DLLs the extension links: next to it, so Python finds them.
if ($env:CONDA_PREFIX) { $dlls = Join-Path $env:CONDA_PREFIX 'Library\bin' } else { $dlls = $null }
foreach ($d in @($dlls) + @(($env:CMAKE_PREFIX_PATH -split ';') | ForEach-Object { if ($_) { Join-Path $_ 'bin' } })) {
  if ($d -and (Test-Path $d)) {
    Get-ChildItem $d -Include 'gmp*.dll', 'libgmp*.dll', 'mpfr*.dll', 'libmpfr*.dll' -Recurse -Depth 0 -ErrorAction SilentlyContinue |
      Copy-Item -Destination (Join-Path $T 'tetranerf\utils\extension') -Force
  }
}
# on stdin: Windows PowerShell drops the double quotes of a native command's multi-line argument
@'
import importlib, torch
for m in ("diff_gaussian_rasterization_ours", "diff_gaussian_rasterization_radegs",
          "diff_gaussian_rasterization_ms", "diff_gaussian_rasterization_sof", "simple_knn._C", "fused_ssim",
          "warp_patch_ncc", "tetranerf.utils.extension"):
    importlib.import_module(m)
print("frame 0 extensions: ok")
'@ | python -
Check 'importing the frame 0 extensions'
# pip only copies nvdiffrast's sources; its plugin is JIT-built on first use, and torch's cache key
# ignores NVCC_APPEND_FLAGS, so drop any plugin built without `milo/raster.py`'s define. Moved aside
# first: the cache is per user, and a plugin that a running job has loaded cannot be deleted yet.
$jit = python -c "from torch.utils.cpp_extension import _get_build_directory as d; print(d('nvdiffrast_plugin', False))"
Check 'locating the nvdiffrast plugin cache'
if (Test-Path $jit) { Rename-Item $jit "nvdiffrast_plugin.stale.$PID" }
Get-ChildItem "$jit.stale.*" -Directory -ErrorAction SilentlyContinue |
  Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
# The evaluation's perceptual metric (LPIPS) loads pretrained weights from torch's cache, downloading them on first
# use: fetched now, so that later runs need no internet (a machine without it: copy the three files there).
$lpips = @'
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
'@
$lpips | python -
if ($LASTEXITCODE -ne 0) {
  Write-Warning ("install.ps1: could not download the LPIPS weights (alexnet-owt-7be5be79.pth, " +
                 "vgg16-397923af.pth, vgg.pth); copy them into " +
                 (python -c "import torch; print(torch.hub.get_dir())") + "\checkpoints")
}
if ($Extensions) { exit 0 }
python -m pip install --no-deps -e $Root; Check 'the editable install'
