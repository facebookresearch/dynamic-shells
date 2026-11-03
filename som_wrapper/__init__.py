# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Shape of Motion (SoM) under the method: bootstrap, data, config, trainer, scene model and run.

Imports only third_party and dynamic_shells; importing it puts the pinned SoM submodule on the
path first.
"""

from som_wrapper import som  # noqa: F401  (must run before anything imports flow3d)
