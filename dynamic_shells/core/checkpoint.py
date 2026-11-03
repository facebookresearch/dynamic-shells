# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Run state any upstream's driver writes: files replaced atomically, and every random generator a run
draws from, saved and restored, so a relaunch continues from its last checkpoint."""

import random
from pathlib import Path

import numpy as np
import torch

from dynamic_shells.core.launch import retrying


def write_atomic(path, write) -> None:
    """`write(file)` into a temporary sibling, then rename it over `path`: a run cut short mid-write
    leaves the previous file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "wb") as f:
        write(f)
    retrying(lambda: tmp.replace(path))


def save_atomic(path, obj) -> None:
    """`torch.save(obj)` through `write_atomic`."""
    write_atomic(path, lambda f: torch.save(obj, f))


def rng_state(**generators) -> dict:
    """The python, numpy, torch and CUDA generators' states, plus each numpy `Generator` passed by name
    (a driver's own sampler)."""
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all(),
            **{name: g.bit_generator.state for name, g in generators.items()}}


def set_rng_state(state: dict, **generators) -> None:
    """Restore what `rng_state` saved, into the global generators and each named `Generator`."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    for name, g in generators.items():
        g.bit_generator.state = state[name]
