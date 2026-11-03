# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""A Panoptic scene in D3DGS's layout (`train_meta.json`, `test_meta.json`, `ims/`, `seg/`,
`init_pt_cld.npz`), and their dataset entries seen as our batch."""

import json
from pathlib import Path

import torch

#: The held-out cameras of `test_meta.json` that the stock D3DGS protocol scores (`scripts/evaluate.py`).
HELD_OUT = (0, 10, 15, 30)


class Panoptic:
    """One scene directory. `meta` is their `md` (train_meta.json), cut to its first `num_frames`
    frames when given (a clip); `root` and `seq` are their `DATA_ROOT` and `seq`."""

    def __init__(self, data_dir, num_frames: int = 0):
        d = Path(data_dir).absolute()
        self.root, self.seq = d.parent, d.name
        with open(d / "train_meta.json") as f:
            md = json.load(f)
        n = len(md["fn"])
        if num_frames:
            if not 2 <= num_frames <= n:  # their save_params stacks frames 0 and 1 at least
                raise ValueError(f"num_frames {num_frames}: {d} has {n} frames, and a run needs 2")
            md = {k: v[:num_frames] if isinstance(v, list) and len(v) == n else v for k, v in md.items()}
        self.meta, self.num_frames = md, len(md["fn"])
        self.entries = None  # `load_entries`

    def num_cams(self, t: int) -> int:
        return len(self.meta["fn"][t])

    def rig(self, frames) -> list[tuple[int, int, torch.Tensor, torch.Tensor]]:
        """Every training view of `frames` as `(t, camera, w2c, K)`: the camera is its index into
        `md['fn'][t]`, as the batches' `cams`."""
        md, f32 = self.meta, dict(dtype=torch.float32)
        return [(t, c, torch.tensor(md["w2c"][t][c], **f32), torch.tensor(md["k"][t][c], **f32))
                for t in frames for c in range(self.num_cams(t))]

    def load_entries(self, T):
        """Their `get_dataset(t)` for every frame, kept on the CPU: images (H, W, 3) and segs as uint8
        (≈3.7 GB for 150 frames of 27 cameras), the rest as they make it (`cam` lives on the GPU)."""

        def cached(e):
            im = (e["im"] * 255).round().to(torch.uint8).permute(1, 2, 0).contiguous().cpu()
            return {**e, "im": im, "seg": e["seg"][0].to(torch.uint8).cpu()}  # 0/1: their seg is a bool PNG

        self.entries = [[cached(e) for e in T.get_dataset(t, self.meta, self.seq)] for t in range(self.num_frames)]

    def entry(self, t: int, c: int) -> dict:
        """Camera `c` of frame `t` exactly as their `get_dataset(t)[c]` (train.py:27-39), by their own
        steps: the image to float, to the GPU, channels first, over 255; the seg as their (fg, 0, bg)."""
        e = self.entries[t][c]
        im = e["im"].float().cuda().permute(2, 0, 1) / 255
        seg = e["seg"].float().cuda()
        return {**e, "im": im, "seg": torch.stack((seg, torch.zeros_like(seg), 1 - seg))}

    @staticmethod
    def batch(entries) -> dict:
        """Their dataset entries (`get_dataset`, which the seam patch makes carry `k`, `w2c` and `t`; one
        entry or a list) as a batch: `plugin/contract.py`'s `BATCH_KEYS` plus `cams`, each camera's index
        into `md['fn'][t]` (their `id`, which also indexes `cam_m`/`cam_c`)."""
        entries = [entries] if isinstance(entries, dict) else entries
        dev = entries[0]["im"].device
        f32 = dict(device=dev, dtype=torch.float32)
        return {"imgs": torch.stack([e["im"].permute(1, 2, 0) for e in entries]),
                "masks": torch.stack([(e["seg"][0] > 0.5).to(e["im"].dtype) for e in entries]),
                "ts": torch.tensor([e["t"] for e in entries], device=dev),
                "w2cs": torch.tensor([e["w2c"] for e in entries], **f32),
                "Ks": torch.tensor([e["k"] for e in entries], **f32),
                "cams": torch.tensor([e["id"] for e in entries], device=dev)}
