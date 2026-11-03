# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""What a training entry point does per launch, for either upstream: hash and back up the code the run
executes (recorded, never compared), read the extensions' build stamp, and read a recipe file without
sections as flags."""

import fnmatch
import hashlib
import os
import shutil
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
#: The method's share of every run's code: itself, and the patches of the rasterizers it builds from
#: third_party/gaussian-wrapping. Each entry point adds its wrapper's share.
METHOD = ("dynamic_shells", "third_party/patches/gw-*.patch")


def code_files(include, exclude=()) -> list[Path]:
    """Every file of `METHOD` and `include` (repo-relative paths or globs) that matches no `exclude`
    glob, caches left out, sorted."""
    out = set()
    for pattern in (*METHOD, *include):
        for p in ROOT.glob(pattern):
            for f in [p] if p.is_file() else p.rglob("*"):
                if (f.is_file() and "__pycache__" not in f.parts
                        and not any(fnmatch.fnmatch(f.relative_to(ROOT).as_posix(), x) for x in exclude)):
                    out.add(f)
    return sorted(out)


def code_sha(files) -> str:
    """Hash of the names, sizes and bytes of `files`: a code tree copied without its .git has no commit to name."""
    h = hashlib.sha256()
    for p in files:
        h.update(f"{p.relative_to(ROOT)}\0{p.stat().st_size}\0".encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def backup(run: Path, sha: str, files):
    """A copy of `files` in `run/code/<sha>/`, once per sha."""
    dst = run / "code" / sha
    if dst.exists():
        return
    tmp = dst.with_name(f".{sha}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    for p in files:
        (tmp / p.relative_to(ROOT)).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, tmp / p.relative_to(ROOT))
    retrying(lambda: tmp.rename(dst))


def retrying(rename):
    """`rename()`, retried for 15 s on PermissionError: on Windows a scanner still reading a fresh
    file or copy denies its rename."""
    for wait in (1, 2, 4, 8, None):
        try:
            return rename()
        except PermissionError:
            if wait is None:
                raise
            time.sleep(wait)


def build_stamp():
    """The build stamp of the compiled extensions this venv runs (`$DS_STAMP`, else `ds-build.stamp` in the venv or
    `.build/`), if any."""
    p = Path(os.environ.get("DS_STAMP") or Path(os.environ.get("VIRTUAL_ENV") or ROOT / ".build") / "ds-build.stamp")
    return p.read_text().strip() if p.is_file() else None


def config_flags(path) -> list[str]:
    """A recipe YAML's flags: nested keys join into a flag path; `true`/`false` are the bare switch and its
    `no-` form."""
    def walk(d, pre):
        for k, v in d.items():
            if isinstance(v, dict):
                yield from walk(v, f"{pre}{k}.")
            else:
                yield from ([f"--{pre}{k}"] if v is True else [f"--{pre}no-{k}"] if v is False
                            else [f"--{pre}{k}", str(v)])
    with open(path) as f:
        return list(walk(yaml.safe_load(f), ""))
