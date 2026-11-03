# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The module system: protocol and discovery (`module.py`), the step context (`ctx.py`), config
groups from module `Cfg`s with the checks on a parsed config (`config.py`), and the contract a wrapper
fulfils for the modules (`contract.py`).

Imports no upstream; a wrapper (`som_wrapper/`, `d3dgs_wrapper/`) binds it to one.
"""
