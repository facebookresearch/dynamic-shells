# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Temporal mesh metrics: foreground face flips and turns, and local-bulge RMS by temporal frequency band."""

from __future__ import annotations

import math

import torch

NAN = float("nan")
BANDS = ((2, 3), (3, 6), (6, 12), (12, 30), (30, 10000))


def foreground_vertices(binding) -> torch.Tensor:
    """(V,) bool: a vertex moves when either pivot of its hosting edge is foreground."""
    method = getattr(binding, "fg_verts", None)
    return method() if method is not None else (binding.pivot_gauss[binding.edge] < binding.num_fg).any(1)


def foreground_faces(binding) -> torch.Tensor:
    """(F,) bool: all three corners are foreground."""
    return foreground_vertices(binding)[binding.faces].all(1)


def face_cross(verts: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    return torch.linalg.cross(verts[faces[:, 1]] - verts[faces[:, 0]],
                              verts[faces[:, 2]] - verts[faces[:, 0]], dim=1)


class Flicker:
    """Face flips and exact atan2 turns between consecutive frames over foreground faces."""

    JUMP_DEG = 30.0

    def __init__(self, faces: torch.Tensor, fg: torch.Tensor):
        self.faces = faces[fg]
        self.prev = None
        self.count = torch.zeros(len(self.faces), dtype=torch.int32, device=faces.device)
        self.per_frame: list[int] = []
        self.jump: list[float] = []
        self.degenerate = 0

    def update(self, verts: torch.Tensor) -> None:
        n = face_cross(verts, self.faces)
        self.degenerate += int((n.norm(dim=1) == 0).sum())
        if self.prev is not None:
            dot = (n * self.prev).sum(1)
            flip = dot < 0
            self.count += flip.int()
            self.per_frame.append(int(flip.sum()))
            angle = torch.atan2(torch.linalg.cross(n, self.prev, dim=-1).norm(dim=1), dot)
            self.jump.append(float((angle > math.radians(self.JUMP_DEG)).float().mean()) if len(n) else NAN)
        self.prev = n

    def summary(self) -> dict:
        n, c = len(self.faces), self.count
        steps = max(len(self.per_frame), 1)
        once, twice, exactly = (int((c >= 1).sum()), int((c >= 2).sum()), int((c == 1).sum()))
        jump = math.fsum(self.jump) / len(self.jump) if self.jump else NAN
        total = int(c.sum())
        return {
            "n_fg_faces": n,
            "frames": len(self.per_frame) + 1,
            "flip_once": once,
            "flip_twice": twice,
            "flip_exactly_once": exactly,
            "flip_once_frac": once / max(n, 1),
            "flip_twice_frac": twice / max(n, 1),
            "flip_exactly_once_frac": exactly / max(n, 1),
            "flip_once_pct": 100.0 * once / max(n, 1),
            "total_flips": total,
            "flips_per_face_per_frame": total / max(n * steps, 1),
            "max_flips_one_face": int(c.max()) if n else 0,
            "jump30_frac": jump,
            "jump30_pct": 100.0 * jump,
            "per_frame_flips": self.per_frame,
            "degenerate_face_frames": self.degenerate,
        }


def unique_edges(faces: torch.Tensor) -> torch.Tensor:
    e = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    return torch.unique(torch.sort(e, dim=1).values, dim=0)


def _adjacency(ei: torch.Tensor, ej: torch.Tensor, vertices: int):
    order = torch.argsort(ei, stable=True)
    nbr = ej[order]
    rowptr = torch.zeros(vertices + 1, dtype=torch.long, device=ei.device)
    rowptr[1:] = torch.bincount(ei, minlength=vertices).cumsum(0)
    return nbr, rowptr


def _rings(centres: torch.Tensor, nbr: torch.Tensor, rowptr: torch.Tensor, k: int, vertices: int):
    c, m = centres.clone(), centres.clone()
    for _ in range(k):
        cnt = rowptr[m + 1] - rowptr[m]
        start = rowptr[m].repeat_interleave(cnt)
        off = torch.arange(int(cnt.sum()), device=m.device) - (cnt.cumsum(0) - cnt).repeat_interleave(cnt)
        key = torch.unique(torch.cat((c, c.repeat_interleave(cnt))) * vertices
                           + torch.cat((m, nbr[start + off])))
        c, m = key // vertices, key % vertices
    return c, m


def rings(centres: torch.Tensor, ei: torch.Tensor, ej: torch.Tensor, k: int, vertices: int):
    """(centre, member) pairs for each centre's inclusive k-ring."""
    nbr, rowptr = _adjacency(ei, ej, vertices)
    return _rings(centres, nbr, rowptr, k, vertices)


class PulseBands:
    """Exact local surface-bulge RMS in temporal frequency bands, in millimetres.

    Ring membership is built in centre chunks, so the expansion's peak memory stays bounded; memberships are int32
    where possible and are consumed chunk by chunk on every frame.
    """

    def __init__(self, faces: torch.Tensor, fg_vertices: torch.Tensor, ring: int = 8, chunk: int = 8192):
        self.faces, self.ring = faces, ring
        fg_faces = fg_vertices[faces].all(1)
        self.centres = torch.unique(faces[fg_faces].flatten())
        edge = unique_edges(faces)
        ei, ej = torch.cat((edge[:, 0], edge[:, 1])), torch.cat((edge[:, 1], edge[:, 0]))
        vertices = int(faces.max()) + 1
        nbr, rowptr = _adjacency(ei, ej, vertices)
        index_dtype = torch.int32 if vertices < 2 ** 31 else torch.int64
        self.parts = []
        for lo in range(0, len(self.centres), chunk):
            centre = self.centres[lo:lo + chunk]
            c, m = _rings(centre, nbr, rowptr, ring, vertices)
            group = torch.searchsorted(centre, c)
            count = torch.zeros(len(centre), device=faces.device).index_add_(
                0, group, torch.ones(len(c), device=faces.device))[:, None]
            self.parts.append((lo, len(centre), m.to(index_dtype), group.to(index_dtype), count))
        self.height: list[torch.Tensor] = []

    def update(self, verts: torch.Tensor) -> None:
        if not len(self.centres):
            self.height.append(verts.new_zeros(0))
            return
        normal = face_cross(verts, self.faces)
        vertex_normal = torch.nn.functional.normalize(
            torch.zeros_like(verts).index_add_(0, self.faces.flatten(), normal.repeat_interleave(3, 0)), dim=-1)
        height = verts.new_empty(len(self.centres))
        for lo, n, m, group, count in self.parts:
            m, group = m.long(), group.long()
            mean = torch.zeros(n, 3, device=verts.device).index_add_(0, group, verts[m]) / count
            centre = self.centres[lo:lo + n]
            height[lo:lo + n] = ((verts[centre] - mean) * vertex_normal[centre]).sum(1)
        self.height.append(height)

    def summary(self) -> dict:
        frames = len(self.height)
        out = {"ring": self.ring, "points": int(len(self.centres)), "bands_frames": [list(x) for x in BANDS]}
        if not frames or not len(self.centres):
            return out | {f"{lo}-{hi}_mm": NAN for lo, hi in BANDS} | {"total_rms_mm": NAN}
        h = torch.stack(self.height)
        t = torch.arange(frames, device=h.device, dtype=torch.float32)
        design = torch.stack((torch.ones_like(t), t), 1)
        h = h - design @ (torch.linalg.pinv(design) @ h)
        power = torch.fft.rfft(h, dim=0).abs().square() / frames
        power[1:] *= 2
        freq = torch.fft.rfftfreq(frames).to(h.device)
        period = torch.where(freq > 0, 1 / freq.clamp_min(1e-9), torch.full_like(freq, 1e9))
        for lo, hi in BANDS:
            sel = (period >= lo) & (period < hi)
            out[f"{lo}-{hi}_mm"] = 1e3 * float((power[sel].sum(0) / frames).sqrt().mean())
        out["total_rms_mm"] = 1e3 * float(h.square().mean(0).sqrt().mean())
        return out
