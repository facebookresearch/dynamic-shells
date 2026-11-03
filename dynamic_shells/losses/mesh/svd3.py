# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""A rotation-preserving SVD of (n, 3, 3) float32 CUDA matrices (`svd3.cu`: one thread each, in double precision),
built on first use as nvdiffrast's plugin is; `torch.linalg.svd` (cuSOLVER's batched Jacobi) if it cannot build, and
off the GPU.

The kernel's `s` are the singular values (descending) and `Vh`'s rows the right singular vectors, but `U` is always a
rotation (`[u0, u1, u0 x u1]`), so `S = U diag(s0, s1, sign(det S det Vh) s2) Vh`, not `U diag(s) Vh` when that sign is
negative. `temporal_arap.edge_rotations` (Kabsch) builds the same rotations from either, to rounding, and the energy
the same residuals; the kernel takes ~1% of cuSOLVER's time.
"""

import glob
import os
import time
from pathlib import Path

import torch
from loguru import logger as guru

_EXT = []  # [module] once built, [None] once the build failed


def _msvc_on_path() -> None:
    """Windows: put the newest MSVC x64 compiler on PATH if `cl` is not (torch's build checks for it; it sets up the
    rest of the compiler's environment itself)."""
    if os.name != "nt" or os.system("where cl.exe >nul 2>nul") == 0:
        return
    rel = r"\Microsoft Visual Studio\*\*\VC\Tools\MSVC\*\bin\Hostx64\x64"
    found = sorted(glob.glob(r"C:\Program Files" + rel) + glob.glob(r"C:\Program Files (x86)" + rel))
    if found:
        os.environ["PATH"] += ";" + found[-1]


#: A build lock older than this is one a killed job left behind (the build takes about a minute): torch would wait
#: on it forever, so it is removed.
STALE_LOCK_S = 15 * 60


def _clear_stale_lock(name: str) -> None:
    """torch's extension build guards its folder with a `lock` file and waits while it exists; a job killed during
    the build leaves it behind, and every later job then waits forever. Remove one older than `STALE_LOCK_S`."""
    try:
        from torch.utils.cpp_extension import _get_build_directory

        lock = Path(_get_build_directory(name, verbose=False)) / "lock"
        age = time.time() - lock.stat().st_mtime
    except (OSError, ImportError, RuntimeError):
        return
    if age > STALE_LOCK_S:
        guru.warning(f"svd3: removing a stale build lock ({age / 60:.0f} min old, left by a stopped job): {lock}")
        lock.unlink(missing_ok=True)


def _ext():
    if not _EXT:
        try:
            from torch.utils.cpp_extension import load

            _msvc_on_path()
            _clear_stale_lock("ds_svd3")
            _EXT.append(load(name="ds_svd3", sources=[str(Path(__file__).with_name("svd3.cu"))],
                             extra_cuda_cflags=["-O3"], verbose=False))
        except Exception as e:  # noqa: BLE001  (no toolchain: cuSOLVER instead, the same rotations, slower)
            guru.warning(f"svd3: the CUDA kernel did not build ({type(e).__name__}: {str(e)[:300]}); "
                         "using torch.linalg.svd")
            _EXT.append(None)
    return _EXT[0]


def svd3(S: torch.Tensor):
    """`(U, s, Vh)` of (n, 3, 3) `S`, s descending, laid out as `torch.linalg.svd`'s (`U` a rotation on the kernel's
    path: see the module docstring)."""
    if S.is_cuda and S.dtype == torch.float32 and (ext := _ext()) is not None:
        return tuple(ext.svd3(S))
    return torch.linalg.svd(S)
