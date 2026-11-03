# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The main table of the paper for one run and mesh: `RUN/eval/paper_main_<mesh>.json`, every field the main table,
the Texture table and the Kubric table read.

    python -m scripts.evaluate main RUN [--mesh live] [--texture both|fixed|frame] [--textures DIR] [--out PATH]
        [--work DIR] [--heldout-masks ROOT] [--data-dir DIR]

The run's mesh is posed at every frame in its dataset's world (`protocol.DatasetMesh`), textured and scored on the
protocol's views (`photometric`), against Kubric's ground-truth depth and normals (`geometry`), tracked (`tracking`:
Kubric 3D tracks, iPhone keypoints) and measured (`shape`: roughness, components). Nothing is written but the json and,
for a fit, its textures in `--work` (`textures/fixed/faces_rgb.npy`, `textures/frame/tNNNN_faces_rgb.npy`, 8-bit, each
with the faces its training views see, `seen.npz`): `--textures` scores given textures in that layout instead of
fitting them. `table` in the json holds the printed cells.
The scene sets each table averages over are the benchmark report's (`scripts/benchmark.py --report`).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from dynamic_shells.eval import geometry, photometric, protocol, shape, tracking
from dynamic_shells.post.view import NotApplicable, run_label, write_json

FORMAT = "ds-paper-main/1"
DATASETS = ("movif", "iphone", "nvidia", "panoptic")
WHICH = {"both": ("frame", "fixed"), "fixed": ("fixed",), "frame": ("frame",)}
#: The fields the tables read besides the textured mesh's, by key in `table`: (part of the json, key there).
FIELDS = {"movif": [("gt", k) for k in ("depth_absrel", "depth_delta_1.05", "normal_mean_deg", "normal_med_deg",
                                        "coverage")] + [("tracking", k) for k in ("epe", "pck_5cm", "pck_10cm",
                                                                                  "avg_pck")],
          "iphone": [("tracking", k) for k in ("epe", "aj", "avg_pck")]}


def parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m scripts.evaluate main", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--mesh", default="live", help="the run's mesh: live (default), qslim, or any meshes/<NAME>.npz")
    p.add_argument("--texture", choices=tuple(WHICH), default="both",
                   help="the textures to fit and score: the fixed one (main table), the per-frame one, or both")
    p.add_argument("--textures", type=Path, help="score these textures (fixed/faces_rgb.npy, frame/tNNNN_faces_rgb.npy, "
                                                 "with their seen.npz if present) instead of fitting them")
    p.add_argument("--out", type=Path, help="the json (default RUN/eval/paper_main_<mesh>.json)")
    p.add_argument("--work", type=Path, help="where a fit's textures go (default RUN/eval/paper_main_<mesh>/)")
    p.add_argument("--heldout-masks", type=Path, help="Panoptic: a directory of <scene>/<cam>/<t:06d>.png held-out "
                                                      "foreground masks (default the scene's own heldout_fg/)")
    p.add_argument("--data-dir", type=Path, help="the scene's data (default the run's)")
    return p.parse_args(argv)


def main(argv=None, wrapper=None) -> dict:
    a = parse(argv)
    from dynamic_shells.milo import raster

    tic = time.perf_counter()
    if not (a.run / "meshes" / f"{a.mesh}.npz").is_file():
        raise NotApplicable(f"no meshes/{a.mesh}.npz")
    view = protocol.open_run(a.run, wrapper, **({"data_dir": a.data_dir} if a.data_dir else {}))
    dataset = protocol.protocol_dataset(view.dataset)
    if dataset not in DATASETS or not (protocol.PROTOCOL_DIR / "views" / dataset / f"{view.scene}.json").is_file():
        raise NotApplicable(f"{view.dataset} {view.scene} is not a scene of the paper's protocol "
                            f"(configs/protocols/paper/views/)")
    raster.require_available()
    root, gt_dir = protocol.data_root(view)
    S = protocol.scene(dataset, view.scene, root, gt_dir, a.heldout_masks)
    if dataset == "panoptic" and S.fg(S.test[0]) is None:
        raise FileNotFoundError(f"no held-out foreground masks for {view.scene} ({S._mask_path(S.test[0]).parent.parent}): "
                                f"python -m scripts.data.panoptic_masks {view.scene}, or --heldout-masks ROOT")
    if S.T != view.num_frames:
        raise ValueError(f"{a.run}: {view.num_frames} frames, the dataset {S.T}")
    mesh = protocol.DatasetMesh(view, a.mesh)
    out = Path(a.out or a.run / "eval" / f"paper_main_{a.mesh}.json")
    work = None if a.textures else Path(a.work or a.run / "eval" / f"paper_main_{a.mesh}") / "textures"
    notes: list[str] = []
    doc = {"format": FORMAT, "run": run_label(view), "mesh": a.mesh, "posing": mesh.posing(), "upstream": view.upstream,
           "dataset": view.dataset, "protocol_dataset": dataset, "scene": view.scene, "step": view.step,
           "frames": S.T, "photometric": None, "gt": None, "gt_per_frame": None, "tracking": None, "table": None,
           "notes": notes}
    which = WHICH[a.texture]
    tex_log: dict = {}
    tex = photometric.textures(S, mesh, which, a.textures, work, tex_log)
    t0 = time.perf_counter()
    seen = photometric.seen_masks(S, mesh, which, a.textures, work, tex_log)
    tex_log["seen_seconds"] = round(time.perf_counter() - t0, 1)
    t0 = time.perf_counter()
    if dataset == "movif":
        G = protocol.movif_gt(S, wrapper)
        doc.update(geometry.evaluate(S, mesh, G))
        doc["tracking"] = tracking.movif(mesh, G, wrapper)
    elif dataset == "iphone":
        try:
            doc["tracking"] = tracking.iphone(S, mesh, wrapper)
        except Exception as e:  # noqa: BLE001  (a failed tracking eval must not lose the rest)
            notes.append(f"tracking: {type(e).__name__}: {str(e)[:300]}")
    else:
        notes.append(f"tracking, gt: none for {dataset}")
    scene_seconds = round(time.perf_counter() - t0, 1)
    doc["photometric"] = photometric.evaluate_views(S, mesh, view, wrapper, tex, seen, tex_log)
    doc.update(shape.evaluate(mesh))
    doc["table"] = table(dataset, doc)
    doc["seconds"] = {"scene_metrics": scene_seconds, "total": round(time.perf_counter() - tic, 1)}
    write_json(out, doc)
    print(f"[evaluate main] {out}: {doc['table']}")
    return doc


def table(dataset: str, doc: dict) -> dict:
    """The cells the tables print, flat: the textured mesh's (`photometric.table_cells`), Kubric's geometry and
    tracking, iPhone's tracking, the roughness and the topology checks."""
    cells = dict(doc["photometric"]["table"]) if doc.get("photometric") else {}
    for part, key in FIELDS.get(dataset, []):
        cells[key] = (doc.get(part) or {}).get(key)
    cells["roughness"] = (doc.get("shape") or {}).get("roughness")
    for key in ("topology_changes", "component_changes"):
        cells[key] = (doc.get("connectivity") or {}).get(key)
    return cells
