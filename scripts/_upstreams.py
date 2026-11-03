# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The upstream registry: `wrapper(upstream)` is that upstream's training and run API (`DATASETS`,
`check_data`, `train`, `view`), imported on first use so that an entry point loads one upstream only.
The one file naming both wrappers."""

import importlib

UPSTREAMS = ("som", "d3dgs")


def wrapper(upstream: str):
    """`som_wrapper.api` or `d3dgs_wrapper.api`."""
    if upstream == "som":
        return importlib.import_module("som_wrapper.api")
    if upstream == "d3dgs":
        return importlib.import_module("d3dgs_wrapper.api")
    raise ValueError(f"unknown upstream {upstream!r}: one of {', '.join(UPSTREAMS)}")
