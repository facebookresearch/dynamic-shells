# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Panoptic floor-slab thickness metric (format `floor/2`)."""

from __future__ import annotations

import math

import torch

from dynamic_shells.post.temporal import foreground_vertices

BAND = 0.3
GRID = 0.01
RANSAC_TOL = 0.02
MAX_TILT_DEG = 30.0


def camera_up_and_centres(view):
    cams = view.cameras("train", [0])[0]
    ups, centres = [], []
    for cam in cams:
        rotation, translation = cam.w2c[:3, :3].double(), cam.w2c[:3, 3].double()
        ups.append(-rotation[1])
        centres.append(-(rotation.T @ translation))
    up = torch.stack(ups).mean(0)
    return up / up.norm(), torch.stack(centres), cams


def fit_floor(vertices, up, n_iter=4000, tol=RANSAC_TOL, seed=0):
    """RANSAC plane normal within MAX_TILT_DEG of camera up; returns n, d, inlier count."""
    gen = torch.Generator(device=vertices.device).manual_seed(seed)
    sample = vertices[torch.randperm(len(vertices), generator=gen, device=vertices.device)[:min(len(vertices), 200_000)]]
    cos_tilt = math.cos(math.radians(MAX_TILT_DEG))
    best, best_n, best_d = -1, None, None
    for _ in range(0, n_iter, 200):
        index = torch.randint(0, len(sample), (200, 3), generator=gen, device=vertices.device)
        point = sample[index]
        normal = torch.linalg.cross(point[:, 1] - point[:, 0], point[:, 2] - point[:, 0], dim=1)
        norm = normal.norm(dim=1, keepdim=True)
        ok = norm[:, 0] > 1e-9
        normal = normal / norm.clamp_min(1e-12)
        normal = torch.where((normal @ up)[:, None] < 0, -normal, normal)
        ok &= (normal @ up) > cos_tilt
        offset = (normal * point[:, 0]).sum(1)
        count = ((sample @ normal.T - offset[None]).abs() < tol).sum(0)
        count[~ok] = -1
        j = int(count.argmax())
        if int(count[j]) > best:
            best, best_n, best_d = int(count[j]), normal[j], offset[j]
    if best_n is None:
        raise ValueError("no floor-plane RANSAC candidate within the camera-up tilt limit")
    normal, offset = best_n, best_d
    for _ in range(2):
        inlier = vertices[(vertices @ normal - offset).abs() < tol]
        centre = inlier.mean(0)
        _, _, vh = torch.linalg.svd(inlier - centre, full_matrices=False)
        normal = vh[-1]
        normal = -normal if float(normal @ up) < 0 else normal
        offset = normal @ centre
    return normal, offset, int(((vertices @ normal - offset).abs() < tol).sum())


def plane_basis(normal):
    axis = torch.tensor([1.0, 0.0, 0.0], dtype=normal.dtype, device=normal.device)
    if abs(float(normal @ axis)) > 0.9:
        axis = torch.tensor([0.0, 0.0, 1.0], dtype=normal.dtype, device=normal.device)
    e1 = torch.linalg.cross(normal, axis, dim=0)
    e1 = e1 / e1.norm()
    return e1, torch.linalg.cross(normal, e1, dim=0)


def seen_counts(points, cameras, near=0.2):
    count = torch.zeros(len(points), dtype=torch.int32, device=points.device)
    for cam in cameras:
        w2c, intrinsics = cam.w2c.double().to(points.device), cam.K.double().to(points.device)
        xyz = points @ w2c[:3, :3].T + w2c[:3, 3]
        z = xyz[:, 2]
        uv = (xyz[:, :2] / z.clamp_min(1e-9)[:, None]) @ intrinsics[:2, :2].T + intrinsics[:2, 2]
        width, height = cam.wh
        count += ((z > near) & (uv[:, 0] >= 0) & (uv[:, 0] < width)
                  & (uv[:, 1] >= 0) & (uv[:, 1] < height)).int()
    return count


def vertical_hits(coords, faces, uv_min, grid, shape, band=BAND, chunk=4_000_000):
    """Intersections of normal-aligned grid rays with triangles in plane coordinates."""
    device = coords.device
    ni, nj = shape
    u0, v0 = uv_min
    a, b, c = coords[faces[:, 0]], coords[faces[:, 1]], coords[faces[:, 2]]
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    keep = det.abs() > 1e-14
    lo = torch.minimum(torch.minimum(a, b), c)[:, :2]
    hi = torch.maximum(torch.maximum(a, b), c)[:, :2]
    i0 = torch.ceil((lo[:, 0] - u0) / grid).long().clamp(0, ni)
    i1 = torch.floor((hi[:, 0] - u0) / grid).long().clamp(-1, ni - 1)
    j0 = torch.ceil((lo[:, 1] - v0) / grid).long().clamp(0, nj)
    j1 = torch.floor((hi[:, 1] - v0) / grid).long().clamp(-1, nj - 1)
    nx, ny = (i1 - i0 + 1).clamp_min(0), (j1 - j0 + 1).clamp_min(0)
    candidates = nx * ny * keep
    face_ids = torch.nonzero(candidates > 0)[:, 0]
    cells, heights = [], []
    cumulative = torch.cumsum(candidates[face_ids], 0)
    start = 0
    while start < len(face_ids):
        base = int(cumulative[start - 1]) if start else 0
        end = int(torch.searchsorted(cumulative, torch.tensor(base + chunk, device=device), right=True))
        end = max(end, start + 1)
        fs = face_ids[start:end]
        per_face = candidates[fs]
        repeat = torch.repeat_interleave(torch.arange(len(fs), device=device), per_face)
        offset = torch.arange(int(per_face.sum()), device=device) - torch.repeat_interleave(
            torch.cumsum(per_face, 0) - per_face, per_face)
        fr = fs[repeat]
        ii = i0[fr] + offset // ny[fr]
        jj = j0[fr] + offset % ny[fr]
        pu, pv = u0 + ii.double() * grid, v0 + jj.double() * grid
        aa, bb, cc, dd = a[fr], b[fr], c[fr], det[fr]
        w1 = ((pu - aa[:, 0]) * (cc[:, 1] - aa[:, 1]) - (cc[:, 0] - aa[:, 0]) * (pv - aa[:, 1])) / dd
        w2 = ((bb[:, 0] - aa[:, 0]) * (pv - aa[:, 1]) - (pu - aa[:, 0]) * (bb[:, 1] - aa[:, 1])) / dd
        w0 = 1 - w1 - w2
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        height = w0 * aa[:, 2] + w1 * bb[:, 2] + w2 * cc[:, 2]
        ok = inside & (height.abs() <= band)
        cells.append((ii * nj + jj)[ok])
        heights.append(height[ok])
        start = end
    if not cells:
        return (torch.zeros(0, dtype=torch.long, device=device),
                torch.zeros(0, dtype=torch.float64, device=device))
    return torch.cat(cells), torch.cat(heights)


def ray_stats(cells, heights, n_cells, selected):
    count = torch.bincount(cells, minlength=n_cells)
    low = torch.full((n_cells,), float("inf"), dtype=heights.dtype, device=heights.device).scatter_reduce(
        0, cells, heights, "amin", include_self=True)
    high = torch.full((n_cells,), -float("inf"), dtype=heights.dtype, device=heights.device).scatter_reduce(
        0, cells, heights, "amax", include_self=True)
    c, thickness = count[selected], (high - low)[selected]
    n = int(selected.sum())
    hit, hit2 = c >= 1, c >= 2

    def quantile(x, q):
        return float(torch.quantile(x.float(), q)) if x.numel() else None

    thick, thick2 = thickness[hit], thickness[hit2]
    if thick.numel() > 5_000_000:
        thick = thick[:5_000_000]
    if thick2.numel() > 5_000_000:
        thick2 = thick2[:5_000_000]
    summary = {
        "rays": n,
        "hit_frac": int(hit.sum()) / max(n, 1),
        "hole_frac": int((c == 0).sum()) / max(n, 1),
        "layers_frac": int((c > 2).sum()) / max(n, 1),
        "layers_frac_of_hit": int((c > 2).sum()) / max(int(hit.sum()), 1),
        "thick_med": quantile(thick, 0.5),
        "thick_p90": quantile(thick, 0.9),
        "thick2_med": quantile(thick2, 0.5),
        "thick2_p90": quantile(thick2, 0.9),
        "top_med": quantile(high[selected][hit], 0.5),
        "bottom_med": quantile(low[selected][hit], 0.5),
        "hits_mean": float(c.float().mean()) if n else None,
    }
    return summary, (count, low, high)


@torch.no_grad()
def score(view, binding, posed) -> dict:
    """Floor/slab score for a Panoptic mesh (format `floor/2`)."""
    faces = binding.faces.long()
    fg_vertices = foreground_vertices(binding)
    fg_faces = fg_vertices[faces].any(1)
    vertices = posed(0).double()
    up, camera_centres, cameras = camera_up_and_centres(view)
    up, camera_centres = up.to(vertices.device), camera_centres.to(vertices.device)
    normal, offset, inliers = fit_floor(vertices[~fg_vertices], up)
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(normal @ up)))))
    e1, e2 = plane_basis(normal)
    centre = camera_centres.mean(0)
    centre = centre - (centre @ normal - offset) * normal
    relative = vertices - centre
    coords = torch.stack((relative @ e1, relative @ e2, vertices @ normal - offset), 1)
    camera_relative = camera_centres - centre
    radius = float(torch.stack((camera_relative @ e1, camera_relative @ e2), 1).norm(dim=1).max())
    ni = nj = int(math.ceil(2 * radius / GRID)) + 1
    u0 = v0 = -radius
    ii, jj = torch.meshgrid(torch.arange(ni, device=vertices.device), torch.arange(nj, device=vertices.device),
                            indexing="ij")
    gu, gv = u0 + ii.reshape(-1).double() * GRID, v0 + jj.reshape(-1).double() * GRID
    points = centre + gu[:, None] * e1 + gv[:, None] * e2
    seen = torch.zeros(ni * nj, dtype=torch.int32, device=vertices.device)
    for start in range(0, len(points), 4_000_000):
        seen[start:start + 4_000_000] = seen_counts(points[start:start + 4_000_000], cameras)
    selected3 = seen >= 3
    selected_half = seen >= (len(cameras) + 1) // 2
    cells, heights = vertical_hits(coords, faces[~fg_faces], (u0, v0), GRID, (ni, nj))
    seen3, (count, _, high) = ray_stats(cells, heights, ni * nj, selected3)
    seen_half, _ = ray_stats(cells, heights, ni * nj, selected_half)

    def sheet(selected):
        hit = selected & (count >= 1)
        height = high[hit]
        result = {"rays": int(hit.sum())}
        if not height.numel():
            return result
        q10, q50, q90 = torch.quantile(height.float()[:5_000_000], torch.tensor(
            [0.1, 0.5, 0.9], device=vertices.device)).tolist()
        result.update(h_q10=q10, h_q50=q50, h_q90=q90, spread_q10_q90=q90 - q10)
        if view.upstream == "d3dgs":
            world = centre + gu[hit, None] * e1 + gv[hit, None] * e2 + height[:, None] * normal
            y10, y50, y90 = torch.quantile((-world[:, 1]).float()[:5_000_000], torch.tensor(
                [0.1, 0.5, 0.9], device=vertices.device)).tolist()
            result.update(above_y0_q10=y10, above_y0_q50=y50, above_y0_q90=y90)
        return result

    feet = []
    for frame in range(view.num_frames):
        fg = posed(frame).double()[fg_vertices]
        feet.append(float(torch.quantile((fg @ normal - offset).float(), 0.001)))
    feet = torch.tensor(feet)
    ui = torch.round((coords[fg_vertices][:, 0] - u0) / GRID).long().clamp(0, ni - 1)
    vi = torch.round((coords[fg_vertices][:, 1] - v0) / GRID).long().clamp(0, nj - 1)
    subject_cells = torch.zeros(ni, nj, device=vertices.device)
    subject_cells[ui, vi] = 1.0
    radius_cells = int(round(0.5 / GRID))
    near_subject = torch.nn.functional.max_pool2d(subject_cells[None, None], 2 * radius_cells + 1,
                                                  stride=1, padding=radius_cells)[0, 0].reshape(-1) > 0
    near = sheet(selected3 & near_subject)
    subject = {"feet_h_median": float(feet.median()), "feet_h_min": float(feet.min())}
    if "h_q50" in near:
        subject["floor_over_feet"] = near["h_q50"] - subject["feet_h_median"]
    half_sheet = sheet(selected_half)
    return {
        "format": "floor/2",
        "floor_plane": {"normal": normal.tolist(), "offset": float(offset), "camera_up": up.tolist(),
                        "tilt_deg": tilt, "inliers_2cm": inliers, "bg_vertices": int((~fg_vertices).sum())},
        "grid": {"spacing": GRID, "radius": radius, "rays": ni * nj, "cams": len(cameras),
                 "seen3_rays": int(selected3.sum()), "seen_half_rays": int(selected_half.sum())},
        "band": BAND,
        "seen3": seen3,
        "seen_half": seen_half | {
            "thick2_p90_cm": None if seen_half["thick2_p90"] is None else 100 * seen_half["thick2_p90"]},
        "sheet_seen_half": half_sheet | {
            "spread_q10_q90_cm": None if "spread_q10_q90" not in half_sheet else 100 * half_sheet["spread_q10_q90"]},
        "sheet_seen3": sheet(selected3),
        "sheet_near_subject": near,
        "subject": subject,
    }
