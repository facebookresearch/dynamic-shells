# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The tetrahedron columns of the paper's tables ("flat tets", "inverted tets"): the shares of nearly flat and of
inverted tetrahedra of a trained run, posed at every frame (`dynamic_shells/post/tet_stats.py` has the definitions
and the statistics).

    python -m scripts.evaluate tets RUN [--mode shells|raw_torn|raw] [--kappa K] [--axis A] [--split S] [--out PATH]

Which tetrahedra each table measures (the default follows the run's dataset):
- Kubric runs (`movif`, `movif_gtd`): `shells`, the per-cluster tetrahedra a shell update builds on the run's final
  state, which the live mesh is marched from;
- Panoptic runs (`panoptic`): `raw_torn`, the same construction on the raw Gaussians of every run, ours included, so
  that runs trained without shells compare: their shortest-axis pivots, one Delaunay per part (`--split
  separate`), torn at kappa = 1 over every frame, one Delaunay per cluster, untrained;
- `raw`: one Delaunay of the raw pivots, no tearing.
The printed cells are `100 x sequence.moving.flat_pos_mean` (0 < signed quality < 5 %, inverted ones apart) and
`100 x sequence.moving.inverted_mean` (signed volume <= 0): over the tetrahedra with a corner on a foreground Gaussian,
pooled over every frame. Table rows average them over the scenes. Writes RUN/eval/paper_tets.json (the full
statistics, `table` = the two cells).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

FORMAT = "ds-paper-tets/1"
#: Each table's tetrahedra, by the run's dataset (module doc); other datasets measure the shells.
TABLE = {"movif": {"mode": "shells"}, "movif_gtd": {"mode": "shells"},
         "panoptic": {"mode": "raw_torn", "kappa": 1.0, "axis": "shortest", "split": "separate"}}
DEFAULT = {"mode": "shells", "kappa": 1.0, "axis": "shortest", "split": "off"}


def settings(dataset: str, mode=None, kappa=None, axis=None, split=None) -> dict:
    """The table's settings for `dataset`, each overridden when given."""
    s = {**DEFAULT, **TABLE.get(dataset, {})}
    given = {"mode": mode, "kappa": kappa, "axis": axis, "split": split}
    return {**s, **{k: v for k, v in given.items() if v is not None}}


def table_cells(doc: dict) -> dict:
    """The two printed cells, in percent, from `tet_stats.tet_quality`'s statistics."""
    s = (doc.get("sequence") or {}).get("moving") or {}
    pct = lambda x: None if x is None else 100.0 * float(x)  # noqa: E731
    return {"flat_pct": pct(s.get("flat_pos_mean")), "inverted_pct": pct(s.get("inverted_mean")),
            "set": "moving: a corner on a foreground Gaussian; pooled over every frame"}


@torch.no_grad()
def measure(view, mode: str = "shells", kappa: float = 1.0, axis: str = "shortest", split: str = "off") -> dict:
    """The statistics of `view`'s tetrahedra of kind `mode`, posed at every frame."""
    from dynamic_shells.core.poses import mesh_pose_at
    from dynamic_shells.post.tet_stats import ParamsShellScene, raw_pivots, raw_tets, raw_torn_tets, shell_tets, \
        tet_quality

    tic = time.perf_counter()
    model = view.model
    frames = list(range(view.num_frames))
    milo = dict(view.cfg.get("milo") or {})
    sdf, extra = None, {}
    if mode == "shells":
        if view.upstream == "d3dgs":  # the saved scene has no parts: lend it the saved occupancy
            with np.load(Path(view.path) / "params.npz") as z:
                occ = torch.tensor(z["occupancy"], device=view.device).float()
            model = ParamsShellScene(model, occ)
        piv, tets, sdf, stats = shell_tets(model, milo, frames)
        extra = {"rebuild": stats, "milo": {k: milo.get(k) for k in ("n_pivots", "cluster_tolerance", "split_fg_bg",
                                                                      "iso")}}
    elif mode == "raw_torn":
        piv, used = raw_pivots(model, axis=axis)
        tets, torn = raw_torn_tets(model, piv, frames, kappa, split)
        extra = {"axis": used, "split": split, "torn": torn}
    elif mode == "raw":
        piv, used = raw_pivots(model, axis=axis)
        tets = raw_tets(piv, split)
        extra = {"axis": used, "split": split}
    else:
        raise ValueError(f"unknown mode {mode!r}: shells, raw_torn or raw")
    st = tet_quality(model, piv, tets, frames, pose_fn=lambda t: mesh_pose_at(model, t, piv.points.device), sdf=sdf)
    doc = {"format": FORMAT, "run": str(view.path), "upstream": view.upstream, "dataset": view.dataset,
           "scene": view.scene, "row": view.cfg.get("row") if isinstance(view.cfg, dict) else None,
           "step": view.step, "mode": mode, **extra, "gaussians": int(model.num_gaussians),
           "fg_gaussians": int(model.num_fg_gaussians), "pivots": int(piv.num_pivots), **st}
    doc["table"] = table_cells(doc)
    doc["seconds"] = round(time.perf_counter() - tic, 1)
    return doc


def parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="tets", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--mode", choices=("shells", "raw_torn", "raw"), help="default: the table's for the run's dataset")
    p.add_argument("--kappa", type=float, help="raw_torn: the tearing tolerance (default 1)")
    p.add_argument("--axis", choices=("auto", "normal", "shortest"), help="raw pivots: the Gaussian axis they sit on "
                   "(default shortest)")
    p.add_argument("--split", choices=("off", "separate"), help="raw pivots: one Delaunay, or one per part (default: "
                   "separate on Panoptic, off elsewhere)")
    p.add_argument("--data-dir", type=Path, help="the scene's data (default cfg.yaml's)")
    p.add_argument("--out", type=Path, help="default RUN/eval/paper_tets.json")
    return p.parse_args(argv)


def main(argv=None, wrapper=None) -> dict:
    a = parse(argv)
    from dynamic_shells.core.runmeta import read_meta
    from dynamic_shells.eval.protocol import open_run
    from dynamic_shells.post.view import write_json

    meta = read_meta(a.run)
    s = settings(meta["dataset"], a.mode, a.kappa, a.axis, a.split)
    kw = {"data_dir": a.data_dir} if a.data_dir else {}
    if meta["upstream"] == "d3dgs":
        kw["bg_pose"] = "frame0"  # the background where the meshes pose it
    view = open_run(a.run, wrapper, **kw)
    doc = measure(view, **s)
    out = a.out or a.run / "eval" / "paper_tets.json"
    write_json(out, doc)
    c = doc["table"]
    print(f"[tets] {view.dataset}/{view.scene} {s['mode']}: flat {c['flat_pct']:.2f} %, inverted "
          f"{c['inverted_pct']:.2f} % ({doc['tets']} tets, {doc['seconds']} s) -> {out}")
    return doc


if __name__ == "__main__":
    raise SystemExit("run it through the entry point: python -m scripts.evaluate tets RUN ...")
