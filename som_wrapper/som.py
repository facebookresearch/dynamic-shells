# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Bootstrap for upstream shape-of-motion (the pinned, patched submodule).

`flow3d` always means upstream here.
"""

import importlib.util
import sys
from pathlib import Path

import torch

SOM = Path(__file__).resolve().parents[1] / "third_party" / "shape-of-motion"
if not (SOM / "flow3d").is_dir():
    raise ImportError(f"no Shape of Motion at {SOM}: som_wrapper runs from the repo (an editable "
                      "install), with `git submodule update --init third_party/shape-of-motion`")
sys.path.insert(0, str(SOM))

import flow3d  # noqa: E402
from flow3d.scene_model import SceneModel  # noqa: E402

assert Path(flow3d.__file__).resolve().is_relative_to(SOM), (
    f"flow3d resolves to {flow3d.__file__}, not {SOM}"
)
assert hasattr(SceneModel, "_rasterize"), (
    f"{SOM} lacks third_party/patches/shape-of-motion-0002-hooks.patch"
)


def load_script(name: str):
    """Upstream `<name>.py` from the submodule root, as module `som_<name>`.

    Cached, because executing it has side effects (`run_training` seeds the RNGs). The global
    matmul precision is restored: `run_training.py:41` sets "high" (TF32) at import, which would
    otherwise leak into every process that imports `som_wrapper.config`.
    """
    mod = sys.modules.get(f"som_{name}")
    if mod is None:
        spec = importlib.util.spec_from_file_location(f"som_{name}", SOM / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        prec = torch.get_float32_matmul_precision()
        try:
            spec.loader.exec_module(mod)
        finally:
            torch.set_float32_matmul_precision(prec)
    return mod
