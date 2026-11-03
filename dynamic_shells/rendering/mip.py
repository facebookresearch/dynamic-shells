# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Adapted from Gaussian Wrapping (scene/gaussian_model.py).
"""Mip-Splatting's 3D smoothing filter.

`filter_3d` is the world size of one pixel at the nearest (frame, camera) pair that sees a
gaussian; `mip_apply` widens every axis to it and scales the opacity by the volume ratio, so a run
must train with it from step 0 (on trained opacities it dims most of the cloud).
"""


import torch

from dynamic_shells.core.poses import for_each_pose

PIXEL_TO_SIGMA = 0.2**0.5
SCREEN_SLACK = 0.15
MIN_DEPTH = 0.2


def mip_apply(scales, opacities, filter_3d):
    """3D mip filter: widen `scales` by `filter_3d` (N, 1), rescale opacity to keep the mass."""
    if filter_3d is None:
        return scales, opacities
    f2 = filter_3d.to(scales) ** 2
    s2 = scales**2
    coef = torch.sqrt(s2.prod(dim=-1) / (s2 + f2).prod(dim=-1).clamp_min(1e-30))
    scales_eff = torch.sqrt(s2 + f2)
    opac_eff = opacities * (coef if opacities.dim() == 1 else coef[..., None])
    return scales_eff, opac_eff


@torch.no_grad()
def compute(model, Ks, w2cs, time_ids=None, img_wh=None):
    """(N, 1) radius over every (frame, camera) pair; unseen gaussians get the largest seen depth.

    `img_wh` only sizes the SCREEN_SLACK frustum test. None reads it per camera off the
    principal point, which is the frame size only for a centred one.
    """
    device = model.fg.params["means"].device
    n = int(model.num_gaussians)
    T = int(w2cs.shape[0])
    dist = torch.full((n,), float("inf"), device=device)
    seen = torch.zeros(n, dtype=torch.bool, device=device)
    focal = float(Ks[:, 0, 0].max())
    if time_ids is None:
        time_ids = torch.arange(T, device=device)

    def visit(i, means, _):
        nonlocal dist, seen
        w2c, K = w2cs[i].to(device), Ks[i].to(device)
        cam = means @ w2c[:3, :3].T + w2c[:3, 3]
        z = cam[:, 2]
        zc = z.clamp_min(1e-3)
        W, H = (float(img_wh[0]), float(img_wh[1])) if img_wh is not None \
            else (2.0 * float(K[0, 2]), 2.0 * float(K[1, 2]))
        x = cam[:, 0] / zc * float(K[0, 0]) + float(K[0, 2])
        y = cam[:, 1] / zc * float(K[1, 1]) + float(K[1, 2])
        on = ((z > MIN_DEPTH)
              & (x >= -SCREEN_SLACK * W) & (x <= (1 + SCREEN_SLACK) * W)
              & (y >= -SCREEN_SLACK * H) & (y <= (1 + SCREEN_SLACK) * H))
        dist = torch.where(on, torch.minimum(dist, zc), dist)
        seen |= on

    for_each_pose(model, time_ids[:T].tolist(), visit, device=device)
    if not bool(seen.any()):
        return torch.zeros(n, 1, device=device)
    dist[~seen] = dist[seen].max()
    return (dist / max(focal, 1e-8) * PIXEL_TO_SIGMA)[:, None]
