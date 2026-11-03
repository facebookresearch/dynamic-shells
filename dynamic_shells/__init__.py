# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Dynamic Shells: surface reconstruction of dynamic scenes, as modules over an upstream's fit.

One contribution = one module, off by default. `plugin/` is the module system, `losses/` holds the
loss terms, `particle_control/` the particle edits and `milo/loop.py` the in-loop mesh. Imports no
upstream: `som_wrapper` drives a Shape of Motion (SoM) run, which with every switch off is stock
SoM. README.md has the loss equation with each term's flag.
"""

from dynamic_shells.plugin import module

module.PLUGINS.append(__name__)
