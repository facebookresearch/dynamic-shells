# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Adapted from Gaussian Wrapping (scene/mesh.py).
"""Differentiable mesh rasterization: vertices, faces and an OpenCV camera in; depth,
view-space normals and coverage out. The only nvdiffrast importer, lazily, so the package
imports without it. Stock nvdiffrast returns vertex-position gradients ~32x too small on
sm_120, silently; `scripts/install.sh` builds it patched, and `nvdr` sets the define the patch reads.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch import Tensor

#: nvdiffrast does no near-plane clipping: a vertex at or behind the eye gives a garbage
#: triangle, not a missing one, so every face touching one closer than this is dropped.
NEAR_EPS = 1e-4

_CTX: dict[str, object] = {}
#: nvdiffrast's CUDA rasterizer splits an image wider or taller than this into tiles (CR_MAXVIEWPORT_SIZE).
MAX_VIEWPORT = 2048


def nvdr():
    # Read when the plugin is JIT-built, on first use.
    flags = os.environ.get("NVCC_APPEND_FLAGS", "")
    if "-DNVDR_NO_COALESCED_ATOMICS" not in flags.split():
        os.environ["NVCC_APPEND_FLAGS"] = f"-DNVDR_NO_COALESCED_ATOMICS {flags}".strip()
    import nvdiffrast.torch as dr

    return dr


def available() -> bool:
    """True if nvdiffrast imports. Says nothing about whether it is CORRECT."""
    try:
        nvdr()
    except ImportError:
        return False
    return True


def context(device: torch.device | str):
    """The process-wide `RasterizeCudaContext` of `device`, cached (~75 ms to build)."""
    key = str(torch.device(device))
    if key not in _CTX:
        _CTX[key] = nvdr().RasterizeCudaContext(device=torch.device(device))
    return _CTX[key]


def require_available() -> None:
    """Raise unless nvdiffrast imports."""
    if not available():
        raise ImportError(
            "the mesh-in-the-loop terms need nvdiffrast, which is not installed. Build it with "
            "scripts/install.sh (it patches the Blackwell gradient bug), or leave the mesh weights at 0."
        )


def to_clip(
    verts: Tensor, w2c: Tensor, K: Tensor, img_wh: tuple[int, int], cull: float = NEAR_EPS
) -> tuple[Tensor, Tensor]:
    """World (V, 3) -> nvdiffrast clip (1, V, 4), plus view-space z (V,).

    `w2c` is OpenCV (y down, +z forward); `K` puts pixel index `i`'s centre at `i + 0.5`
    (as `rendering/ours`).
    `y_ndc = 2*v/H - 1` with `v` measured down puts output row 0 on the top image row, so
    nothing is flipped; the mesh is mirrored in NDC y, harmless since nvdiffrast does not
    cull backfaces and normals are resolved against the camera. Clip z is an OpenGL depth
    map over a detached near/far derived from the vertices beyond `cull`: only the z-test
    ordering uses it.
    """
    W, H = int(img_wh[0]), int(img_wh[1])
    v_cam = verts @ w2c[:3, :3].transpose(0, 1) + w2c[:3, 3]
    z = v_cam[:, 2]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x_clip = 2.0 * fx * v_cam[:, 0] / W + (2.0 * cx / W - 1.0) * z
    y_clip = 2.0 * fy * v_cam[:, 1] / H + (2.0 * cy / H - 1.0) * z
    with torch.no_grad():
        finite = z[torch.isfinite(z) & (z > cull)]
        near = float(finite.min()) * 0.5 if finite.numel() else NEAR_EPS
        far = float(finite.max()) * 2.0 if finite.numel() else 1.0
        near = max(near, NEAR_EPS)
        far = max(far, near * 10.0)
    z_clip = z * (far + near) / (far - near) - 2.0 * far * near / (far - near)
    return torch.stack([x_clip, y_clip, z_clip, z], dim=-1)[None], z


def visible_faces(z_view: Tensor, faces: Tensor, near: float = NEAR_EPS) -> Tensor:
    """(F,) bool: faces with every vertex strictly in front of the camera (beyond `near`)."""
    ok = torch.isfinite(z_view) & (z_view > near)
    return ok[faces].all(dim=1)


def in_view(clip: Tensor, faces: Tensor) -> Tensor:
    """(F,) bool: False where all 3 vertices lie beyond one side plane of `clip` (1, V, 4)
    (`x > w`, `x < -w`, `y > w` or `y < -w`), a face that covers no pixel centre. Meaningful
    only where `visible_faces` holds (`w > 0`)."""
    x, y, _, w = clip[0].unbind(1)
    out = (x > w).byte() | (x < -w).byte() << 1 | (y > w).byte() << 2 | (y < -w).byte() << 3
    return (out[faces[:, 0]] & out[faces[:, 1]] & out[faces[:, 2]]) == 0


def face_normals(verts_cam: Tensor, faces: Tensor) -> Tensor:
    """(F, 3) unit view-space face normals with `<n, centroid> < 0`: marching tetrahedra
    gives no consistent winding, so the sign is resolved towards the camera."""
    a, b, c = verts_cam[faces[:, 0]], verts_cam[faces[:, 1]], verts_cam[faces[:, 2]]
    n = torch.linalg.cross(b - a, c - a, dim=-1)
    n = F.normalize(n, dim=-1, eps=1e-12)
    facing = (n * (a + b + c)).sum(-1, keepdim=True) > 0
    return torch.where(facing, -n, n)


def manifold_edge_cos(verts: Tensor, faces: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """The two faces `(fa, fb)` of each edge exactly two faces share (a rim or a 3+-face pinch has
    no dihedral), and the cosine between their normals."""
    e = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    key = e.amin(1) * (int(faces.max()) + 1) + e.amax(1)
    _, inv, count = torch.unique(key, return_inverse=True, return_counts=True)
    h = torch.nonzero(count[inv] == 2).flatten()
    h = h[inv[h].argsort(stable=True)]
    a, b = h[0::2], h[1::2]
    v0, v1, v2 = verts[faces].unbind(1)
    n = F.normalize(torch.linalg.cross(v1 - v0, v2 - v0, dim=-1), dim=-1, eps=1e-20)
    fa, fb = a % len(faces), b % len(faces)
    cos = (n[fa] * n[fb]).sum(-1)
    # Marching tetrahedra winds faces arbitrarily. Consistently wound neighbours walk their shared
    # edge in opposite directions, so where both walk it the same way one normal is flipped.
    up = e[:, 0] < e[:, 1]
    return fa, fb, torch.where(up[a] == up[b], -cos, cos)


def rasterize(verts: Tensor, faces: Tensor, w2c: Tensor, K: Tensor, img_wh: tuple[int, int],
              near: float = NEAR_EPS):
    """Cull (faces with a vertex at view z <= `near`, `visible_faces`) and rasterize:
    `(rast, clip, z_view, keep, tri)`. `rast` (1, H, W, 4) is
    `(u, v, z/w, id + 1)`, `id` indexing `tri = faces[keep]`, not `faces`; None when no face
    survives the cull (reachable in training): nvdiffrast raises on an empty triangle list.
    `keep` also drops the faces `in_view` rejects: nvdiffrast caps a draw at 2^24 triangles
    ("subtriangle count overflow"), which is also where its float32 ids stop being exact."""
    W, H = int(img_wh[0]), int(img_wh[1])
    clip, z_view = to_clip(verts, w2c, K, img_wh, near)
    clip = clip.contiguous()  # nvdiffrast rejects non-contiguous inputs
    keep = visible_faces(z_view, faces, near) & in_view(clip, faces)
    tri = faces[keep].to(torch.int32).contiguous()
    if tri.shape[0] == 0:
        return None, clip, z_view, keep, tri
    rast, _ = nvdr().rasterize(context(verts.device), clip, tri, (H, W))
    if max(W, H) > MAX_VIEWPORT:
        # nvdiffrast draws a larger image in tiles, and a tiled draw that has to grow the context's buffers returns
        # with a tile empty; the same draw again runs on the grown buffers.
        rast, _ = nvdr().rasterize(context(verts.device), clip, tri, (H, W))
    return rast, clip, z_view, keep, tri


def interpolate(attr: Tensor, rast: Tensor, tri: Tensor, clip: Tensor | None = None) -> Tensor:
    """(1, V, C) vertex attribute -> (1, H, W, C), perspective-correct. Antialiased against
    `clip` if given: the only source of silhouette gradient, and it blends edge pixels with
    the background's 0."""
    out, _ = nvdr().interpolate(attr.contiguous(), rast, tri)
    return out if clip is None else nvdr().antialias(out.contiguous(), rast, clip, tri)


def render(
    verts: Tensor,          # (V, 3) world space, differentiable
    faces: Tensor,          # (F, 3) long
    w2c: Tensor,            # (4, 4)
    K: Tensor,              # (3, 3)
    img_wh: tuple[int, int],
    *,
    antialias: bool = True,
    need_normal: bool = True,
    attrs: Tensor | None = None,        # (V, C) extra per-vertex channels
    face_attrs: Tensor | None = None,   # (F, C) extra per-FACE channels
    near: float = NEAR_EPS,             # view z at or nearer than which faces are dropped
) -> dict[str, Tensor]:
    """Rasterize a mesh; every image is 0 off `coverage`. A scene whose gaussian renders draw
    nothing nearer than some plane passes it as `near` (its `mesh_near`; D3DGS: 0.2, where both
    gaussian kernels cull), so the mesh is seen as the gaussians are.

    * `depth` (H, W, 1) view-space z; `attrs` (H, W, C) if given. Interpolated,
      antialiased if `antialias`, differentiable in `verts` / `attrs`.
    * `normal` (H, W, 3) the covering triangle's flat face normal (a scatter-added vertex
      normal would blur the creases the loss places), antialiased if `antialias`.
    * `face_attrs` (H, W, C) if given: one flat value per triangle, differentiable in
      `face_attrs` only and never antialiased (it would bake a dark fringe into a fit).
    * `coverage` (H, W) bool, from the raw rasterizer, so antialiasing never blends it;
      `faces_drawn` (F,) bool, what survived the near-plane cull, not `rasterize`'s `keep`
      (the logged `mesh_faces_drawn` counts this set).

    With nothing drawn every image is a zero still attached to `verts` (and `face_attrs`),
    so a term summed over an empty mask keeps its graph.
    """
    W, H = int(img_wh[0]), int(img_wh[1])
    rast, clip, z_view, keep, tri = rasterize(verts, faces, w2c, K, img_wh, near)
    drawn = visible_faces(z_view, faces, near)
    if rast is None:
        zero = verts.sum() * 0.0
        out = {
            "depth": zero.expand(H, W, 1),
            "coverage": torch.zeros(H, W, dtype=torch.bool, device=verts.device),
            "faces_drawn": drawn,
        }
        if need_normal:
            out["normal"] = zero.expand(H, W, 3)
        if attrs is not None:
            out["attrs"] = zero.expand(H, W, attrs.shape[1])
        if face_attrs is not None:
            out["face_attrs"] = (face_attrs.sum() * 0.0).expand(H, W, face_attrs.shape[1])
        return out

    cov = rast[0, ..., 3] > 0
    # Gathers go through `cov` only: off it `fid` is -1, which indexes the last face and
    # would scatter every miss into it on the way back (and gathering the whole frame is
    # ~6x slower on a mesh that does not fill it).
    fid = rast[0, ..., 3].long() - 1
    aa = clip if antialias else None
    out = {"depth": interpolate(z_view[None, :, None], rast, tri, aa)[0] * cov[..., None],
           "coverage": cov, "faces_drawn": drawn}

    if attrs is not None:
        out["attrs"] = interpolate(attrs[None], rast, tri, aa)[0] * cov[..., None]

    if face_attrs is not None:
        fa = face_attrs[keep]
        img = fa.new_zeros(H, W, fa.shape[1])
        img[cov] = fa[fid[cov]]
        out["face_attrs"] = img

    if need_normal:
        v_cam = verts @ w2c[:3, :3].transpose(0, 1) + w2c[:3, 3]
        u, inv = torch.unique(fid[cov], return_inverse=True)
        n_face = face_normals(v_cam, tri[u].long())
        normal = n_face.new_zeros(H, W, 3)
        normal[cov] = n_face[inv]
        if antialias:
            normal = nvdr().antialias(normal[None].contiguous(), rast, clip, tri)[0]
        out["normal"] = normal * cov[..., None]

    return out
