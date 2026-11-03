# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The tet suite's maps and energies.

A tet's corners move affinely, so the map between two of its shapes is one 3x3 matrix. With `D` the
edge matrix `[p1 - p0, p2 - p0, p3 - p0]`:

- the shape matrix `S = D W^-1` maps the regular tet `W` onto the tet; `S_c` for the live canonical
  tet, `S_t` for the tet posed at frame t;
- the motion matrix `J = D_t D_c^-1` maps the canonical tet onto the posed one.

`milo.tets.triangulate` winds every tet positive at the Delaunay, so `det S < 0` means the tet has
turned over since then: `det S_c` for the canonical tet, `det S_t` for the posed one. `det J`'s sign
reads the posed tet against the live canonical, so the motion terms skip tets whose canonical has
turned over or gone flat (`valid_rest`, below `milo.tets.FLAT`), which are `shape`'s on the canonical, and
posed tets with `det J <= 0`, which are `shape`'s on the posed tet: on those AMIPS(J) is unbounded.

Every determinant goes through `soft_det`, `h(s) = (s + sqrt(s^2 + 4 DELTA^2)) / 2`, after
Escobar et al. 2003, who untangle and smooth a tet mesh at once by putting `h` for `det` in a shape
measure: `h` is about `s` above `DELTA`, `DELTA` at 0, and falls toward 0 as `s` goes negative, so
each energy stays finite and keeps rising through flat and inside out.

- `shape(v)`, on `S`: `tr(S^T S) / h(det S)^(2/3) - 3`, the conformal AMIPS of Fu et al. 2015
  against the regular tet as in Hu et al. 2018, with `h`. It is taken on the tet scaled to unit RMS
  edge: AMIPS is blind to size, `h` is not, and at that size `tr(S^T S) = 3` and `det S` is the
  `milo.tets.signed_quality` in [-1, 1], so `DELTA` means the same for every tet. 0 for the regular tet, 19
  for a flat one, 27 to 160 inside out.
- `shear(J)`: `tr(J^T J) / h(det J)^(2/3) - 3`, the same AMIPS on the motion: 0 iff the motion is a
  rotation times a scale.
- `volume(J)`: `log(h(det J))^2`, the volume term of compressible Neo-Hookean elasticity (Smith et
  al. 2018 on its `log det` at inversion): a doubling and a halving cost about the same.
- `inversion(det J, eps)`: `relu(eps - det J)`, Knupp 2001's untangling hinge on Irving et al.
  2004's `det F` (the `mesh.jacobian` term).

References:

- Fu, Liu, Guo. Computing Locally Injective Mappings by Advanced MIPS. ACM Trans. Graph. 34(4),
  2015. https://doi.org/10.1145/2766938
- Hu, Zhou, Gao, Jacobson, Zorin, Panozzo. Tetrahedral Meshing in the Wild. ACM Trans. Graph.
  37(4), 2018. https://doi.org/10.1145/3197517.3201353
- Escobar, Rodriguez, Montenegro, Montero, Gonzalez-Yuste. Simultaneous untangling and smoothing of
  tetrahedral meshes. Comput. Methods Appl. Mech. Eng. 192, 2003.
  https://doi.org/10.1016/S0045-7825(03)00299-8
- Smith, de Goes, Kim. Stable Neo-Hookean Flesh Simulation. ACM Trans. Graph. 37(2), 2018.
  https://doi.org/10.1145/3180491
- Knupp. Hexahedral and Tetrahedral Mesh Untangling. Engineering with Computers 17(3), 2001.
  https://doi.org/10.1007/s003660170006
- Irving, Teran, Fedkiw. Invertible Finite Elements for Robust Simulation of Large Deformation.
  SCA 2004. https://doi.org/10.1145/1028523.1028541
"""

import math

import torch
from torch import Tensor

from dynamic_shells.milo.tets import FLAT, mean_sq_edge, signed_quality

#: `soft_det`'s `h(0)`: on `S` at unit RMS edge a shape quality, on `J` a volume ratio.
DELTA = 0.05
#: The unit regular tet's edge matrix `W`, inverted: `S = D W_INV` maps the regular tet onto the tet
#: with edges `D`.
W_INV = torch.linalg.inv(torch.tensor([[1.0, 0.5, 0.5],
                                       [0.0, math.sqrt(3.0) / 2.0, math.sqrt(3.0) / 6.0],
                                       [0.0, 0.0, math.sqrt(2.0 / 3.0)]], dtype=torch.float64))


def soft_det(s: Tensor) -> Tensor:
    """`h(s) = (s + sqrt(s^2 + 4 DELTA^2)) / 2`: positive, about `s` above `DELTA`. Below 0 it is taken as
    `2 DELTA^2 / (sqrt(s^2 + 4 DELTA^2) - s)`, the same number: the sum cancels to 0 in float32 once `-s` is
    past about 1e4, and `hypot` keeps `s^2` from overflowing."""
    pos, r = s >= 0, torch.hypot(s, torch.full_like(s, 2.0 * DELTA))
    # Each branch finite on both sides, or `where`'s backward multiplies a 0 by an inf.
    return torch.where(pos, 0.5 * (s + r), 2.0 * DELTA * DELTA / (r + torch.where(pos, s, -s)))


def shape(v: Tensor) -> Tensor:
    """(..., 4, 3) corners -> (...): `tr(S^T S) / h(det S)^(2/3) - 3` at unit RMS edge."""
    l2 = mean_sq_edge(v)
    d = edge_matrix(v) / l2.clamp_min(1e-24).sqrt()[..., None, None]
    S = d @ W_INV.to(v)
    e = (S * S).sum((-1, -2)) / soft_det(det3(S)).pow(2.0 / 3.0) - 3.0
    # Corners closer than this coincide in float32: no shape, scored as flat.
    return torch.where(l2 > 1e-24, e, 3.0 * DELTA ** (-2.0 / 3.0) - 3.0)


def volume(J: Tensor) -> Tensor:
    """(..., 3, 3) -> (...): `log(h(det J))^2`."""
    return torch.log(soft_det(det3(J))).pow(2)


def inversion(det: Tensor, eps: float) -> Tensor:
    return torch.relu(eps - det)


def edge_matrix(v: Tensor) -> Tensor:
    """(..., 4, 3) corners -> (..., 3, 3), the edges off corner 0 as columns."""
    return (v[..., 1:, :] - v[..., :1, :]).transpose(-1, -2)


def det3(m: Tensor) -> Tensor:
    """(..., 3, 3) -> (...), in closed form: `torch.linalg.det`'s backward goes through an inverse,
    and a tet crossing `det = 0` makes it singular."""
    return (m[..., 0, :] * torch.linalg.cross(m[..., 1, :], m[..., 2, :], dim=-1)).sum(-1)


def jacobians(rest: Tensor, posed: Tensor) -> Tensor:
    """(M, 4, 3) rest and (..., M, 4, 3) posed corners -> (..., M, 3, 3) `J = D_posed D_rest^-1`."""
    return edge_matrix(posed) @ torch.linalg.inv_ex(edge_matrix(rest)).inverse  # `inv` without the error-check sync


@torch.no_grad()
def valid_rest(rest: Tensor) -> Tensor:
    """(M, 4, 3) canonical corners -> (M,) bool: wound as at the Delaunay and not flat, so `J` is
    defined and its sign reads the posed tet."""
    return signed_quality(rest) >= FLAT
