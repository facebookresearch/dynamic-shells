# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The `--tracks.*` modules: how the 2D track loss's prediction is formed, applied in
`ShellsTrainer._track_predictions`."""

from dataclasses import dataclass

from dynamic_shells.plugin.module import Module, register


@register
class HalfPixel(Module):
    """half-pixel track target (principal-point frame -> pixel indices)

    `ShellsTrainer._track_predictions` subtracts the shift."""

    name = "tracks.half_pixel"
    order = 1001
    upstreams = ("som",)  # SoM's 2D track targets

    @dataclass
    class Cfg:
        on: bool = False

    def pre_step(self, ctx):
        ctx.tracks_shift = 0.5
