# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Shape of Motion's training API (`scripts/train.py --upstream som`, through `scripts/_upstreams.py`): the
datasets it reads and their check, the three stages, and a run's view.

- `init`: SoM's initialisation from the tracks (upstream `initialize_and_checkpoint_model`), saved as
  `RUN/checkpoints/last.ckpt` at epoch 0 with every random generator's state.
- `fit --init INIT`: upstream `run_training.main` with `ShellsTrainer`, in the shared fit loop
  (`som_wrapper.trainer.fit`), from INIT's last.ckpt, copied in at the first launch (`warm_start`). An init
  run's generators carry on, so an init then a fit trains as `all` does. INIT may also be a trained run: a
  warm start with this run's recipe.
- `all`: the same, the init included.

Per launch: `cfg.launch-N.yaml` (code sha, build stamp, warm start), the code backup `RUN/code/<sha>/`, the
resume check against `cfg.yaml` (the resolved flags and the run's identity; paths may change), the
dataset's scene normalisation as `RUN/scene_norm_dict.pth`, and a final save. A finished run is left alone.
"""

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import torch
import yaml
from loguru import logger as guru

from dynamic_shells.core import checkpoint, freeze, launch, runmeta
from som_wrapper import som
from som_wrapper.config import build_config, check_resume
from som_wrapper.trainer import ShellsTrainer, fit

#: Dataset -> SoM's `data:<subcommand>`. MOVi-F scenes are laid out as iPhone ones (`movif_gtd`: GT depth).
DATASETS = {"iphone": "iphone", "nvidia": "nvidia", "custom": "custom", "davis": "davis", "movif": "iphone",
            "movif_gtd": "iphone"}
#: A SoM run's code, besides the method's (`launch.METHOD`): its wrapper, the entry points, the recipes and
#: SoM's patches; recorded (`code_sha`) and backed up, never compared. The install scripts count for no
#: upstream (the build stamp records what they built).
CODE = ("som_wrapper", "scripts", "configs", "third_party/patches/shape-of-motion-*.patch")
NOT_CODE = ("scripts/install.*",)
#: What SoM's init reads, besides the dataset's `data` block: a fit refuses an init that differs in any.
INIT_KEYS = ("data_subcommand", "num_fg", "num_bg", "num_motion_bases", "seed")
#: Knobs a checkpoint records in `_extra_state`: restored before `alloc`, they would override the fit's recipe.
RECIPE_STATE = ("rendering.ours", "rendering.mip")


def code_files() -> list[Path]:
    return launch.code_files(CODE, NOT_CODE)


def code_sha() -> str:
    """The sha of the code a SoM run executes, which names its backup."""
    return launch.code_sha(code_files())


def check_data(dataset: str, data_dir) -> None:
    """Raise unless `data_dir` holds `dataset`'s marker: iPhone's metadata.json, NVIDIA's camera_paths/,
    MOVi-F's movif.json naming the dataset, custom's and DAVIS's camera file with no splits/."""
    d = Path(data_dir)
    if dataset not in DATASETS:
        raise ValueError(f"SoM reads {', '.join(DATASETS)}, not {dataset!r}")
    if not d.is_dir():
        raise FileNotFoundError(f"--data-dir {d}: no such directory")
    marker = {"iphone": "metadata.json", "nvidia": "camera_paths", "movif": "movif.json",
              "movif_gtd": "movif.json"}.get(dataset)
    if marker and not (d / marker).exists():
        raise ValueError(f"{d} is no {dataset} scene: it lacks {marker}")
    if marker == "movif.json" and (got := json.loads((d / marker).read_text()).get("dataset")) != dataset:
        raise ValueError(f"{d} is a {got} layout, not {dataset}")
    if not marker:
        if not (any(d.glob("*.npz")) or (d / "droid_recon.npy").is_file()):
            raise ValueError(f"{d} is no {dataset} scene: it lacks a camera file (<name>.npz or droid_recon.npy)")
        if (d / "splits").exists():
            raise ValueError(f"{d} is no {dataset} scene: it has splits/, as iPhone and NVIDIA scenes do")


def argv(flags, meta) -> list[str]:
    """`build_config`'s arguments: the seed, `flags` but `--data.*`, then `data:<subcommand>`, the data dir
    and the `--data.*` flags (tyro reads a subcommand's flags after it)."""
    groups = []
    for t in flags:
        if t.startswith("data:") or t.startswith("--data.data-dir") or t.startswith("--work-dir"):
            raise ValueError(f"{t}: scripts/train.py sets it (--dataset, --data-dir, --work-dir)")
        if t.startswith("--") or not groups:
            groups.append([t])
        else:
            groups[-1].append(t)
    own = [t for g in groups if not g[0].startswith("--data.") for t in g]
    data = [t for g in groups if g[0].startswith("--data.") for t in g]
    seed = [] if meta.get("seed") is None else ["--core.trainer.seed", str(meta["seed"])]
    return ["--work-dir", str(meta["work_dir"]), *seed, *own, f"data:{DATASETS[meta['dataset']]}",
            "--data.data-dir", str(meta["data_dir"]), *data]


def config(flags, meta):
    """The run's `ShellsTrainConfig`: `flags` parsed, then the identity `scripts/train.py` gives it."""
    cfg = build_config(argv(flags, meta))
    cfg.upstream, cfg.dataset, cfg.scene, cfg.stage = "som", meta["dataset"], meta["scene"], meta["stage"]
    cfg.init, cfg.row, cfg.seed = meta.get("init"), meta.get("row"), cfg.core.trainer.seed
    return cfg


def train(argv, meta) -> int:
    """One launch of the run `meta` names (`scripts/train.py`), with module and SoM flags `argv`."""
    torch.set_float32_matmul_precision("high")  # as upstream run_training.py:41 (load_script undoes it)
    cfg = config(argv, meta)
    run = Path(cfg.work_dir)
    last = run / "checkpoints" / "last.ckpt"
    record = {"code_sha": code_sha(), "build_stamp": launch.build_stamp()}
    if (run / "cfg.yaml").exists():  # upstream main overwrites it
        check_resume(yaml.safe_load((run / "cfg.yaml").read_text()), cfg)
    if last.exists():
        if cfg.stage == "init":
            guru.info(f"{run}: init complete; nothing to do")
            return 0
        ck = torch.load(last, map_location="cpu", weights_only=False, mmap=True)
        epoch, step = ck.get("epoch", 0), ck.get("global_step", 0)
        del ck  # a live mapping keeps Windows from rewriting last.ckpt
        if epoch >= freeze.run_epochs(cfg):  # --core.trainer.frozen-scale's extra epochs included
            guru.info(f"run complete at step {step}; nothing to do")
            return 0
    elif cfg.stage == "fit":
        record["warm_started_from"] = warm_start(cfg, last)
    run.mkdir(parents=True, exist_ok=True)
    n = len(list(run.glob("cfg.launch-*.yaml"))) + 1
    with open(run / f"cfg.launch-{n}.yaml", "w") as f:
        yaml.dump({**record, **asdict(cfg)}, f, default_flow_style=False)
    launch.backup(run, record["code_sha"], code_files())
    torch.autograd.set_detect_anomaly(cfg.core.trainer.detect_anomaly)
    if cfg.stage == "init":
        return init(cfg, last)
    trainer_cls = ShellsTrainer.bind(cfg)
    som.load_script("run_training").set_seed(cfg.core.trainer.seed)
    fit(cfg, trainer_cls)  # the shared loop; its last step is the final save, as epoch num_epochs
    keep_scene_norm(cfg, run)
    return 0


def init(cfg, last: Path) -> int:
    """`run_training.main` up to its initialisation, which it would then train from: the same seeding,
    datasets and `initialize_and_checkpoint_model`. The checkpoint adds the generators' state there."""
    rt = som.load_script("run_training")
    with open(last.parents[1] / "cfg.yaml", "w") as f:  # what main writes
        yaml.dump(asdict(cfg), f, default_flow_style=False)
    rt.set_seed(cfg.core.trainer.seed)
    train_dataset = rt.get_train_val_datasets(cfg.data, load_val=True)[0]
    keep_scene_norm(cfg, last.parents[1])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tmp = last.with_name(".init.ckpt")  # main skips the init when its path exists
    tmp.unlink(missing_ok=True)
    rt.initialize_and_checkpoint_model(cfg, train_dataset, device, str(tmp), vis=cfg.vis_debug, port=cfg.port)
    rng = checkpoint.rng_state()
    ck = torch.load(tmp, map_location="cpu", weights_only=False)
    checkpoint.save_atomic(last, {**ck, "rng": rng})
    tmp.unlink()
    guru.info(f"init saved to {last}")
    return 0


def keep_scene_norm(cfg, run: Path) -> None:
    """The scene normalisation this launch's dataset cached in its data dir, as `RUN/scene_norm_dict.pth`:
    exact, where one solved from the checkpoint's float32 cameras is not."""
    src = Path(cfg.data.data_dir) / "flow3d_preprocessed" / "cache" / "scene_norm_dict.pth"
    if src.is_file():
        shutil.copyfile(src, run / "scene_norm_dict.pth")


def warm_start(cfg, last: Path) -> str:
    """Copy INIT's (`cfg.init`) last.ckpt to `last`, once INIT is a SoM run of the same data, scene, seed and
    init sizes; -> `INIT@step`, for the launch record."""
    src = Path(cfg.init)
    raw = yaml.safe_load((src / "cfg.yaml").read_text())
    meta = runmeta.meta_of(raw)
    if meta["upstream"] != "som":
        raise ValueError(f"--init {src}: a {meta['upstream']} run, not a SoM one")
    if meta["stage"] == "init" and not (src / "checkpoints" / "last.ckpt").exists():
        raise ValueError(f"--init {src}: the init has not finished")
    mine, theirs = asdict(cfg), {**raw, "seed": meta["seed"], "scene": meta["scene"]}
    keys = [*INIT_KEYS, "scene"] + (["dataset"] if raw.get("dataset") else [])
    bad = [f"{k}: {theirs.get(k)!r} vs {mine[k]!r}" for k in keys if theirs.get(k) != mine[k]]
    bad += [f"data.{k}: {theirs['data'].get(k)!r} vs {v!r}" for k, v in mine["data"].items()
            if k != "data_dir" and theirs["data"].get(k) != v]
    if bad:
        raise ValueError(f"--init {src} reads other data or settings than this run: " + ", ".join(bad))
    ck = torch.load(src / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=False)
    for k in RECIPE_STATE:
        ck["model"].get("_extra_state", {}).pop(k, None)
    checkpoint.save_atomic(last, ck)
    return f"{src}@{ck.get('global_step', 0)}"


def view(run, **kw):
    """The run's `RunView` (`dynamic_shells/post/view.py`): `som_wrapper/view.py`'s."""
    from som_wrapper import view as v

    return v.load(run, **kw)


# The pieces of Shape of Motion the evaluation (`dynamic_shells/eval`) calls, whichever upstream trained the run.
def photometric(device=None):
    """SoM's masked metric classes as one function, (pred, gt, mask) -> {psnr, ssim, lpips}."""
    from som_wrapper import view as v

    return v.photometric(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def iphone_keypoints(data_dir, make_model, w2c0, device=None) -> dict:
    """SoM's iPhone keypoint scores of the model `make_model(transfm, scale)` builds in SoM's normalised world of
    `data_dir` (`som_wrapper.view.dataset_keypoints`)."""
    from som_wrapper import view as v

    return v.dataset_keypoints(data_dir, make_model, w2c0, device)


def movif_ground_truth(scene_dir, gt_dir, cams):
    """A movif-bench v1 scene's ground truth in its own (Kubric) world: `som_wrapper.movif.MovifGT` at scale 1."""
    import numpy as np

    from som_wrapper import movif

    return movif.MovifGT(scene_dir, gt_dir, 1.0, np.eye(4), cams)


def movif_tracks(G, model):
    """(N, T, 3) tracks of the ground truth `G`'s queries by `model` (`som_wrapper.movif.predict_tracks`)."""
    from som_wrapper import movif

    return movif.predict_tracks(None, G, model=model)
