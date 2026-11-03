# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Uniform Laplacian smoothing of the posed marched surface.

`mean_i |L v_i|` with `L = D^-1 A - I`, pytorch3d's `uniform` variant. The adjacency is over unique
undirected edges: marching emits a triangle soup, so a plain cat of the face pairs double-counts
neighbours and reweights `deg`.
"""


import torch
from torch import Tensor



def unique_undirected_edges(faces: Tensor, num_verts: int) -> Tensor:
    """(E, 2) long, sorted per row and unique, self-edges dropped: pytorch3d's `edges_packed`.

    One packed int64 key, not `torch.unique(dim=0)`: a 1-D sort, ~6x faster at ~1M faces.
    """
    e = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], dim=0)
    lo = torch.minimum(e[:, 0], e[:, 1])
    hi = torch.maximum(e[:, 0], e[:, 1])
    keep = lo != hi
    lo, hi = lo[keep], hi[keep]
    key = torch.unique(lo * int(num_verts) + hi)
    return torch.stack([key // int(num_verts), key % int(num_verts)], dim=1)


def adjacency(faces: Tensor, num_verts: int, dtype=torch.float32) -> tuple[Tensor, Tensor, Tensor]:
    """`(e0, e1, inv)`: the unique undirected edges and each vertex's `1 / degree`, which depend on the faces only,
    so every pose of one marched surface shares them."""
    edges = unique_undirected_edges(faces, num_verts)
    e0, e1 = edges[:, 0], edges[:, 1]
    deg = torch.zeros(num_verts, device=faces.device, dtype=dtype)
    ones = torch.ones(e0.shape[0], device=faces.device, dtype=dtype)
    deg.index_add_(0, e0, ones)
    deg.index_add_(0, e1, ones)
    # pytorch3d: an isolated vertex gets a zero row of D^-1 A, so `L v_i = -v_i`.
    inv = torch.where(deg > 0, 1.0 / deg.clamp(min=1.0), torch.zeros_like(deg))
    return e0, e1, inv


def laplacian_offsets(verts: Tensor, faces: Tensor, adj: tuple | None = None) -> Tensor:
    """(V, 3) `L v`: mean of neighbours minus self; `adj` is `adjacency(faces, V)` if given."""
    e0, e1, inv = adj if adj is not None else adjacency(faces, verts.shape[0], verts.dtype)
    return LaplacianOffsets.apply(verts, e0, e1, inv)


class LaplacianOffsets(torch.autograd.Function):
    """`nbr * inv - verts`, `nbr` the sum of each vertex's neighbours over the undirected edges `(e0, e1)`: the
    operations autograd would record, in its order forward and backward, but the backward keeps only the edges and
    `inv`, not the two (E, 3) gathers that `index_add_` saves as its source."""

    @staticmethod
    def forward(ctx, verts: Tensor, e0: Tensor, e1: Tensor, inv: Tensor) -> Tensor:
        nbr = torch.zeros_like(verts)
        nbr.index_add_(0, e0, verts[e1])
        nbr.index_add_(0, e1, verts[e0])
        ctx.save_for_backward(e0, e1, inv)
        return nbr * inv[:, None] - verts

    @staticmethod
    def backward(ctx, grad: Tensor):
        e0, e1, inv = ctx.saved_tensors
        g = grad * inv[:, None]
        out = -grad
        out = out + torch.zeros_like(grad).index_put_((e0,), g[e1], accumulate=True)
        out = out + torch.zeros_like(grad).index_put_((e1,), g[e0], accumulate=True)
        return out, None, None, None


def laplacian_smoothing(verts: Tensor, faces: Tensor, adj: tuple | None = None) -> Tensor:
    """`mean_i ||L v_i||` (L2 norm, not squared); an attached zero with no faces."""
    if faces.numel() == 0:
        return verts.sum() * 0.0
    return laplacian_offsets(verts, faces, adj).norm(dim=1).mean()
