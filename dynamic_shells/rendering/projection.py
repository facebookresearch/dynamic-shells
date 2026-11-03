# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Adapted from Gaussian Wrapping (utils/graphics_utils.py, utils/geometry_utils.py).
"""OpenCV camera -> 3DGS rasterizer conventions, per-pixel rays and the depth-normal stencil.

Pure torch: nothing here needs the ours_stochastic extension.
"""

import math
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import Tensor


def intrinsics(K) -> tuple[float, float, float, float]:
    """`(fx, fy, cx, cy)` of a (3, 3) `K` as Python floats, in one read of a device tensor."""
    k = K.tolist() if isinstance(K, Tensor) else K
    return float(k[0][0]), float(k[1][1]), float(k[0][2]), float(k[1][2])


def camera_matrices(w2c: Tensor, K: Tensor, img_wh, znear: float = 0.01, zfar: float = 100.0):
    """OpenCV `w2c` + `K` -> `(world_view, full_proj, campos, tanfovx, tanfovy)`, row-vector form.

    Each convention fails silently if inverted: `world_view` is `w2c^T`, `full_proj` is
    `world_view @ P^T` in that order, and `campos` is row 3 of `world_view`'s inverse.
    """
    W, H = int(img_wh[0]), int(img_wh[1])
    fx, fy, cx, cy = intrinsics(K)

    tanfovx = W / (2.0 * fx)
    tanfovy = H / (2.0 * fy)
    fovx = 2.0 * math.atan(tanfovx)
    fovy = 2.0 * math.atan(tanfovy)

    # A rendered depth range legitimately starts at 0 (no tau crossing): clamp, never divide by 0.
    znear = max(float(znear), 1e-6)
    zfar = max(float(zfar), znear + 1e-6)
    # The focal lengths go through the fov and back (not `fx`, `fy`), reproducing upstream's rounding exactly.
    tanHalfFovY = math.tan(fovy / 2)
    tanHalfFovX = math.tan(fovx / 2)
    px = W / (2.0 * tanHalfFovX)
    py = H / (2.0 * tanHalfFovY)
    left = -cx / px * znear
    right = (W - cx) / px * znear
    bottom = -cy / py * znear
    top = (H - cy) / py * znear

    P = torch.zeros(4, 4)  # filled on the host, then one copy
    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    # Negated vs glFrustum: the kernel looks down +z, and `ndc2Pix` must put the optical axis
    # on pixel index cx - 0.5 (gsplat's convention). The unnegated sign mirrors the principal
    # point, moving every pixel by (W - 2cx, H - 2cy); both terms are exactly 0 for a centred K.
    P[0, 2] = -(right + left) / (right - left)
    P[1, 2] = -(top + bottom) / (top - bottom)
    P[3, 2] = 1.0
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)

    P = P.to(w2c.device)
    world_view = w2c.transpose(0, 1).contiguous()
    full_proj = world_view @ P.transpose(0, 1)
    campos = torch.linalg.inv_ex(world_view).inverse[3, :3]  # `inverse()` without its wait for the error check
    return world_view, full_proj.contiguous(), campos.contiguous(), tanfovx, tanfovy


def view_ray_dirs(K: Tensor, img_wh, device) -> Tensor:
    """(3, H, W) per-pixel view-space ray directions with z = 1.

    `ndc2Pix` puts pixel centres on integer indices, so the principal point is index cx - 0.5.
    """
    return _ray_dirs(*intrinsics(K), int(img_wh[0]), int(img_wh[1]), torch.device(device))


@lru_cache(maxsize=64)
def _ray_dirs(fx: float, fy: float, cx: float, cy: float, W: int, H: int, device) -> Tensor:
    """`view_ray_dirs`, computed once per camera: callers never write to it."""
    u = torch.arange(W, device=device, dtype=torch.float32)
    v = torch.arange(H, device=device, dtype=torch.float32)
    grid_x, grid_y = torch.meshgrid(u, v, indexing="xy")
    return torch.stack(
        [(grid_x - (cx - 0.5)) / fx, (grid_y - (cy - 0.5)) / fy, torch.ones_like(grid_x)], dim=0)


def depth_pp_scale(K: Tensor, img_wh, device) -> Tensor | None:
    """(H, W, 1) factor taking the kernel's depth to true view-space z; None for a centred K.

    The kernel finds the crossing distance `t` along the TRUE ray but writes `t * rln` with
    `rln` built from the image centre (`render_forward.cu:424-425, 664`), so
    `z_true = z_kernel * |r_centred| / |r_true|`. Its backward divides by the same centred
    `rln`, so autograd through this factor gives the exact `dz_true/dt`.
    """
    return _depth_pp_scale(*intrinsics(K), int(img_wh[0]), int(img_wh[1]), torch.device(device))


@lru_cache(maxsize=64)
def _depth_pp_scale(fx: float, fy: float, cx: float, cy: float, W: int, H: int, device) -> Tensor | None:
    """`depth_pp_scale`, computed once per camera: callers never write to it."""
    if cx == W / 2.0 and cy == H / 2.0:
        return None
    centred = torch.tensor([[fx, 0.0, W / 2.0], [0.0, fy, H / 2.0], [0.0, 0.0, 1.0]])
    r_centred = view_ray_dirs(centred, (W, H), device).norm(dim=0)
    r_true = _ray_dirs(fx, fy, cx, cy, W, H, device).norm(dim=0)
    return (r_centred / r_true)[..., None]


def depth_to_view_normal(depth: Tensor, K: Tensor, detach: bool = True) -> Tensor:
    """(H, W) or (H, W, 1) view-space z -> (H, W, 3) view-space unit normals; 1-px border 0.

    The depth-normal loss passes `detach=False`: upstream backpropagates through both normals.
    """
    d = depth if not detach else depth.detach()
    d = d.float()
    if d.dim() == 3:
        d = d[..., 0]
    H, W = d.shape
    points = d[None] * view_ray_dirs(K, (W, H), d.device)
    out = torch.zeros_like(points)
    dx = points[:, 2:, 1:-1] - points[:, :-2, 1:-1]
    dy = points[:, 1:-1, 2:] - points[:, 1:-1, :-2]
    out[:, 1:-1, 1:-1] = F.normalize(torch.cross(dx, dy, dim=0), dim=0)
    return out.permute(1, 2, 0)


def normal_thickness_factor(normal: Tensor, K: Tensor, cos_min: float = 0.0):
    """(H, W, 3) view normals -> `(factor, accepted)`, both (H, W).

    A camera-z gap times `factor = |<r, n>| / r_z` (unit ray r) is the slab thickness along
    the normal; pixels with `|cos| < cos_min` are rejected, not corrected.
    """
    H, W = normal.shape[:2]
    rays = view_ray_dirs(K, (W, H), normal.device).permute(1, 2, 0)
    r = F.normalize(rays, dim=-1)
    n = F.normalize(normal, dim=-1, eps=1e-8)
    cos_theta = (r * n).sum(dim=-1).abs()
    factor = cos_theta / r[..., 2].clamp_min(1e-6)
    accepted = (cos_theta >= float(cos_min)) & (normal.norm(dim=-1) > 1e-6)
    return factor, accepted


def stencil_valid(depth_hw: Tensor) -> Tensor:
    """(H, W) -> (H, W) bool: all five taps of the central-difference stencil have a crossing."""
    ok = depth_hw > 0
    valid = torch.zeros_like(ok)
    valid[1:-1, 1:-1] = (
        ok[2:, 1:-1] & ok[:-2, 1:-1] & ok[1:-1, 2:] & ok[1:-1, :-2] & ok[1:-1, 1:-1]
    )
    return valid
