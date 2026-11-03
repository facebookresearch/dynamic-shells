# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The paper's evaluation of a run, one table per module, each reached through `python -m scripts.evaluate <table>`.

`TABLES` maps a table name to its module, a plain dict (add a line to add a table). A table module has
`main(argv=None, wrapper=None)`: `argv` its own arguments, `wrapper` the upstream registry (`scripts/_upstreams.py`'s
`wrapper`, upstream name -> its API). Nothing here imports an upstream: a module reaches a run (`protocol.open_run`)
and the upstream's own metric code through `wrapper`. The protocol (views, masks, scene sets) is `protocol.py`, read
from `configs/protocols/paper/`; `docs/reproduce.md` says which table reads which output.
"""

import importlib

TABLES = {
    "main": "dynamic_shells.eval.main",  # Table 2, the Texture table, the Kubric table: eval/paper_main_<mesh>.json
    "tets": "dynamic_shells.eval.tets",  # flat / inverted tetrahedra: eval/paper_tets.json
    "lidar": "dynamic_shells.eval.lidar",  # depth and normals against the iPhone LiDAR: eval/paper_lidar_<what>.json
    "separation": "dynamic_shells.eval.separation",  # Kubric objects apart / intact: eval/paper_separation_<mesh>.json
    "carried": "dynamic_shells.eval.carried",  # a first-frame TSDF carried by the Gaussians: eval/paper_carried_*.json
    "chamfer": "dynamic_shells.eval.chamfer",  # Kubric Chamfer to the true objects: eval/paper_chamfer_<mesh>.json
}


def table(name: str):
    """The module of table `name`."""
    if name not in TABLES:
        raise ValueError(f"table {name!r}: one of {', '.join(TABLES)}")
    return importlib.import_module(TABLES[name])
