# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Everything post-hoc, written once for both upstreams against a run's view (`view.RunView`):
the gaussians' scores (`evaluate`), mesh extraction (`extract`), the textured mesh (`texture`), the mesh
metrics (`metrics`) and trajectory videos (`render`). The views are `som_wrapper/view.py` and
`d3dgs_wrapper/view.py`; nothing here imports an upstream."""
