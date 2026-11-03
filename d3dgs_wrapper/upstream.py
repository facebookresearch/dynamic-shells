# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Bootstrap for upstream Dynamic 3D Gaussians (D3DGS; the pinned, patched submodule).

`load()` returns their `train.py`, loaded as module `d3dgs_train` (our `scripts/train.py` would shadow
`import train`), with the submodule root first on the path so that its `helpers` and `external` are
theirs. Their functions are reached through it: `T.get_loss`, `T.densify`, `T.setup_camera`,
`T.calc_psnr`, `T.Renderer`, ...; `external()` is their `external.py` (`remove_points`).
"""

import importlib.util
import sys
from pathlib import Path

D3DGS = Path(__file__).resolve().parents[1] / "third_party" / "dynamic-3d-gaussians"
PATCH = "third_party/patches/dynamic-3d-gaussians-0001-seams.patch"
#: A line of the seam patch in each file it patches, checked before anything of theirs runs: an
#: unpatched `helpers.py` would otherwise fail on its `import open3d`.
SEAMS = {"train.py": "RENDER_HOOK = None", "helpers.py": "def sklearn_knn("}


def load(data_root=None):
    """Their `train` module (imported once), with `DATA_ROOT` set when given. Their `OUTPUT_ROOT` is left
    alone: the tracker and the refine hand RUN's root to their `save_params`."""
    T = sys.modules.get("d3dgs_train")
    if T is None:
        T = _import()
    if data_root is not None:
        T.DATA_ROOT = str(data_root)
    return T


def external():
    """Their `external.py` (`remove_points`, `densify`, ...), loaded with their `train.py`, which imports
    only part of it."""
    load()
    return sys.modules["external"]


def _import():
    if not (D3DGS / "train.py").is_file():
        raise ImportError(f"no Dynamic 3D Gaussians at {D3DGS}: d3dgs_wrapper runs from the repo (an "
                          "editable install), with `git submodule update --init third_party/dynamic-3d-gaussians`")
    if bare := [f for f, line in SEAMS.items() if line not in (D3DGS / f).read_text()]:
        raise ImportError(f"{D3DGS} lacks {PATCH} ({', '.join(bare)} unpatched): `bash scripts/install.sh --patches`")
    import torch  # noqa: F401  (their rasterizer extension links torch's libraries without an RPATH)
    try:
        import diff_gaussian_rasterization  # noqa: F401
    except ImportError as e:
        raise ImportError("no D3DGS rasterizer (`diff_gaussian_rasterization`): "
                          "`bash scripts/install.sh --extensions` builds it") from e
    if str(D3DGS) not in sys.path:
        sys.path.insert(0, str(D3DGS))
    spec = importlib.util.spec_from_file_location("d3dgs_train", D3DGS / "train.py")
    T = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = T
    try:  # a failed load leaves no `d3dgs_train` behind, so the next `load()` retries
        spec.loader.exec_module(T)
        for name in ("helpers", "external"):
            f = Path(sys.modules[name].__file__).resolve()
            if not f.is_relative_to(D3DGS):
                raise ImportError(f"`{name}` resolves to {f}, not {D3DGS}: another `{name}` was imported first")
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    return T
