# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Dynamic 3D Gaussians (D3DGS) under the method: bootstrap (`upstream`), Panoptic data (`data`), the scene
façade (`scene`), and the two stages, each with its trainer façade: the tracker (`track`, stock or with our
step terms) and the refine (`refine`, every frame jointly).

Imports only third_party and dynamic_shells; `upstream.load()` puts the pinned, patched D3DGS
submodule on the path. Never imports som_wrapper.
"""
