# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Shape of Motion's per-frame image tensors held compactly in host RAM, with the same values.

Their datasets keep every frame as float32 (`imgs`, `valid_masks`, `masks`, `covisible_masks`), each read from an 8-bit
PNG and divided by 255. A fit only indexes them, frame by frame, so `fit` swaps each for `U8Frames`, which holds the
8-bit codes and divides on indexing: a frame reads exactly the same float32 values (checked over the whole tensor at
the swap; a tensor that is not k/255 values stays as it is). This cuts the frames' host RAM about 4x, in the main
process and in each DataLoader worker's copy.
"""

from __future__ import annotations

import torch
from loguru import logger as guru

FIELDS = ("imgs", "valid_masks", "masks", "covisible_masks")


class U8Frames:
    """(N, ...) float32 frames of k/255 values, held as uint8. `x[i]` is exactly the float32 the tensor held; any other
    use materialises the whole float32 tensor once (and says so)."""

    def __init__(self, u8: torch.Tensor):
        self.u8 = u8

    @classmethod
    def of(cls, x: torch.Tensor) -> "U8Frames | None":
        if x.dtype != torch.float32 or x.device.type != "cpu":
            return None
        u8 = torch.round(x * 255.0).clamp_(0, 255).to(torch.uint8)
        return cls(u8) if torch.equal(u8 / 255.0, x) else None

    def __getitem__(self, i):
        return self.u8[i] / 255.0

    def __len__(self) -> int:
        return len(self.u8)

    @property
    def shape(self):
        return self.u8.shape

    @property
    def dtype(self):
        return torch.float32

    @property
    def device(self):
        return self.u8.device

    def float32(self) -> torch.Tensor:
        return self.u8 / 255.0

    def _whole(self, why: str) -> torch.Tensor:
        guru.warning(f"U8Frames {tuple(self.u8.shape)}: {why} materialises the whole float32 tensor")
        return self.float32()

    def __getattr__(self, name):
        if name.startswith("__") or name == "u8":  # pickling and copying look these up before `u8` exists
            raise AttributeError(name)
        return getattr(self._whole(f".{name}"), name)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        def plain(a):
            return a._whole(getattr(func, "__name__", "a torch op")) if isinstance(a, U8Frames) else a
        args = tuple(plain(a) for a in args)
        kwargs = {k: plain(v) for k, v in (kwargs or {}).items()}
        return func(*args, **kwargs)


def _binary(op):
    def f(self, other):
        return op(self._whole(op.__name__), other.float32() if isinstance(other, U8Frames) else other)

    def r(self, other):
        return op(other, self._whole(op.__name__))
    return f, r


for _name, _op in (("mul", torch.mul), ("add", torch.add), ("sub", torch.sub), ("truediv", torch.div)):
    _f, _r = _binary(_op)
    setattr(U8Frames, f"__{_name}__", _f)
    setattr(U8Frames, f"__r{_name}__", _r)


def compact(*datasets) -> None:
    """Swap each dataset's float32 frame tensors (FIELDS) for `U8Frames` where that is exact."""
    saved = 0
    for ds in datasets:
        if ds is None:
            continue
        for name in FIELDS:
            x = getattr(ds, name, None)
            if isinstance(x, torch.Tensor) and (u := U8Frames.of(x)) is not None:
                setattr(ds, name, u)
                saved += x.nelement() * 3
    if saved:
        guru.info(f"frames held as 8-bit codes (the same values): {saved / 2**30:.2f} GB of host RAM freed")
