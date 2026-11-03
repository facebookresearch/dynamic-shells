# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""A run's data config and dataset, rebuilt from its parsed cfg.yaml."""

import json
import os.path as osp

from PIL import Image

from flow3d.data import (
    CasualDataset,
    CustomDataConfig,
    DavisDataConfig,
    iPhoneDataConfig,
    iPhoneDataset,
    NvidiaDataConfig,
    NvidiaDataset,
)

#: The `data:<name>` subcommands of upstream `TrainConfig`. cfg.yaml records the name as
#: `data_subcommand`, because the iPhone and Nvidia configs have identical fields.
DATA_SUBCOMMANDS = {
    "iphone": iPhoneDataConfig,
    "davis": DavisDataConfig,
    "custom": CustomDataConfig,
    "nvidia": NvidiaDataConfig,
}


def data_subcommand(data_cfg) -> str:
    for name, cls in DATA_SUBCOMMANDS.items():
        if type(data_cfg) is cls:
            return name
    raise ValueError(f"Unknown data config: {data_cfg}")


def data_config_from_train_cfg(train_cfg: dict, **overrides):
    """The typed data config of a parsed cfg.yaml, keyed on its `data_subcommand`.

    A cfg.yaml without that key goes through `_probe_subcommand`.
    `overrides` replace fields before construction, e.g. `split="val"`.
    """
    data = {**train_cfg["data"], **overrides}
    return DATA_SUBCOMMANDS[train_cfg.get("data_subcommand") or _probe_subcommand(data)](**data)


def dataset_from_train_cfg(train_cfg: dict, **overrides):
    data_cfg = data_config_from_train_cfg(train_cfg, **overrides)
    cls = {iPhoneDataConfig: iPhoneDataset, NvidiaDataConfig: NvidiaDataset}.get(
        type(data_cfg), CasualDataset
    )
    return cls(**vars(data_cfg))


def _probe_subcommand(data: dict) -> str:
    """"iphone" or "nvidia" for a `data` block that did not record which.

    The directory layouts cannot tell them apart. Two things do: `NvidiaDataConfig` admits no
    `camera_type` but "original", and only the iPhone frames have the alpha channel that
    `iPhoneDataset` reads as its valid mask.
    """
    data_dir = data.get("data_dir")
    if not data_dir or not osp.isdir(data_dir):
        raise FileNotFoundError(f"data_dir {data_dir!r} from cfg.yaml does not exist on this host")
    if "split" not in data:
        raise ValueError(f"cfg.yaml for {data_dir} lacks `data_subcommand`; add davis|custom")
    if data.get("camera_type") != "original":
        return "iphone"
    with open(osp.join(data_dir, "splits", "train.json")) as f:
        frame = json.load(f)["frame_names"][0]
    with Image.open(osp.join(data_dir, "rgb", "1x", f"{frame}.png")) as im:
        return "iphone" if "A" in im.getbands() else "nvidia"
