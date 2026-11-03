# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# Adapted from Gaussian Wrapping (gaussian_renderer/ours.py, diff_gaussian_rasterization_ours).
# Extended with our tau-isosurface rasterizer, third_party/patches/gw-ours-stochastic.patch.
"""The `ours_stochastic` tau-isosurface rasterizer, its forward-only kernels past the render (the
prune score and the occupancy at points), and the `rendering.ours` backend module.

The rendered depth is the view-space z of the `T_p(t) = tau` transmittance isosurface along
each ray, not an alpha-weighted mean; `tau = 0.5` is the median surface. The extension is
built by `scripts/install.sh`; this file imports on a host without it.
"""


import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from dynamic_shells.rendering.projection import camera_matrices, depth_pp_scale

IMPORT_ERROR: Exception | None = None
try:  # pragma: no cover - depends on the built extension
    from diff_gaussian_rasterization_ours_stochastic import (
        GaussianRasterizationSettings,
        GaussianRasterizer,
    )
except Exception as exc:  # pragma: no cover
    GaussianRasterizationSettings = None
    GaussianRasterizer = None
    IMPORT_ERROR = exc

# The kernel gates a crossing on `T <= tau - 0.05` (`render_forward.cu:573`), so at
# tau <= ~0.0501 every pixel returns depth 0.
TAU_MIN = 0.1
TAU_MAX = 0.95
DEFAULT_TAU = 0.5
# px^2 added to the cov2D diagonal, with opacity compensation. The kernel's own 0.0 makes
# sub-pixel shape-of-motion gaussians nearly vanish; 0.3 is gsplat's `eps2d`.
DEFAULT_KERNEL_SIZE = 0.3
# 0.0 = the kernel's compiled `SAMPLE_RANGE = 0.4` world units (`config.h:36`); every pass uses it.
DEFAULT_SAMPLE_RANGE = 0.0


def is_available() -> bool:
    """True when the CUDA extension imported successfully."""
    return GaussianRasterizer is not None


def require_available() -> None:
    if not is_available():
        raise ImportError(
            "the ours_stochastic rasterizer is not built: "
            f"{type(IMPORT_ERROR).__name__}: {IMPORT_ERROR}. Build it with scripts/install.sh"
        )


def make_raster_settings(W, H, cams, kernel_size, bg, require_depth, sample_range, tau, tau_map):
    world_view, full_proj, campos, tanfovx, tanfovy = cams
    return GaussianRasterizationSettings(
        image_height=H, image_width=W, tanfovx=tanfovx, tanfovy=tanfovy,
        kernel_size=float(kernel_size), bg=bg, scale_modifier=1.0, viewmatrix=world_view,
        projmatrix=full_proj, sh_degree=0, sg_degree=0, campos=campos, prefiltered=False,
        require_depth=bool(require_depth), debug=False, sample_range=float(sample_range),
        tau=min(max(float(tau), TAU_MIN), TAU_MAX), tau_map=tau_map,
    )


def prep_camera(w2c, K, img_wh, opacities, znear: float = 0.01):
    """-> `(W, H, camera_matrices, (N, 1) opacities)` for one camera; needs the extension."""
    require_available()
    W, H = int(img_wh[0]), int(img_wh[1])
    return (W, H, camera_matrices(w2c, K, (W, H), znear=znear),
            opacities[:, None] if opacities.dim() == 1 else opacities)


def rasterize(
    means: Tensor,  # (N, 3)
    quats: Tensor,  # (N, 4) wxyz
    scales: Tensor,  # (N, 3)
    opacities: Tensor,  # (N,) or (N, 1)
    colors: Tensor,  # (N, 3)
    w2c: Tensor,  # (4, 4) OpenCV world-to-camera
    K: Tensor,  # (3, 3)
    img_wh,
    bg_color: Tensor,  # (3,)
    tau: float = DEFAULT_TAU,
    kernel_size: float = DEFAULT_KERNEL_SIZE,
    sample_range: float = DEFAULT_SAMPLE_RANGE,
    require_depth: bool = True,
    xys: Tensor | None = None,
    tau_map: Tensor | None = None,
    znear: float = 0.01,
) -> dict:
    """One pass for one camera -> img (H,W,3), depth (H,W,1; 0 = no crossing), alpha (H,W,1),
    normal (H,W,3; view space, not camera-facing), radii (N,) int32, means2d (N,3).

    `xys` is the screen-space gradient sink; a C-camera caller passes slices of one (C,N,3)
    leaf so `.grad` lands on a tensor in the graph. `tau_map` (H,W) overrides `tau`. `znear` is
    the projection's near plane (D3DGS's cameras: 1.0); the kernel culls at view z <= 0.2 whatever
    it is, and reads neither NDC z nor the far plane, so it moves no pixel.
    """
    W, H, cams, opacities = prep_camera(w2c, K, img_wh, opacities, znear)
    N = means.shape[0]
    device = means.device

    # The kernel's means2D grad is in NDC units; gsplat's (and the densify gate's) in pixels.
    # A scaled view of the leaf makes autograd deposit pixels into `xys.grad`.
    if xys is None:
        xys = torch.zeros(
            N, 3, dtype=means.dtype, device=device, requires_grad=torch.is_grad_enabled()
        )
    ndc_per_pixel = torch.tensor([2.0 / W, 2.0 / H, 1.0], dtype=means.dtype, device=device)
    means2d = xys * ndc_per_pixel

    if tau_map is not None:
        if tau_map.shape != (H, W):
            raise ValueError(f"tau_map must be ({H}, {W}), got {tuple(tau_map.shape)}")
        tau_map = tau_map.to(torch.float32).clamp(TAU_MIN, TAU_MAX).contiguous()

    rasterizer = GaussianRasterizer(raster_settings=make_raster_settings(
        W, H, cams, kernel_size, bg_color, require_depth, sample_range, tau, tau_map))
    # Dead spherical-gaussian slots (`sg_degree = 0`), positional in the C++ tuple.
    color, radii, mdepth, alpha, normal = rasterizer(
        means3D=means,
        means2D=means2d,
        opacities=opacities.contiguous(),
        shs=None,
        sg_axis=torch.zeros(N, 0, 3, device=device),
        sg_sharpness=torch.zeros(N, 0, device=device),
        sg_color=torch.zeros(N, 0, 3, device=device),
        colors_precomp=colors.contiguous(),
        scales=scales.contiguous(),
        rotations=quats.contiguous(),
        cov3D_precomp=None,
    )

    depth = mdepth.permute(1, 2, 0)
    if require_depth:
        scale = depth_pp_scale(K, (W, H), device)
        if scale is not None:
            depth = depth * scale  # out of place: autograd saved `mdepth`

    return {
        "img": color.permute(1, 2, 0),
        "depth": depth,
        "alpha": alpha.permute(1, 2, 0),
        "normal": normal.permute(1, 2, 0),
        "radii": radii,
        "means2d": xys,
    }


def knobs(model, *names) -> dict:
    """rendering.ours' knobs (both unless `names`): its cfg's, else the defaults."""
    cfg = getattr(getattr(model, "backend", None), "cfg", None)
    defaults = {"tau": DEFAULT_TAU, "kernel_size": DEFAULT_KERNEL_SIZE}
    return {k: float(getattr(cfg, k, defaults[k])) for k in names or defaults}


def recomputed(fn, *args, **kw):
    """`fn(*args, **kw)`, its saved buffers rebuilt in the backward instead of held until it
    (`torch.utils.checkpoint`): the same outputs and gradients for less memory and one more forward.
    No early stop: when the kernel Function is the pass's last saver, early stop raises inside its
    `save_for_backward` on recompute, and the recomputed outputs and buffers left in `ctx.to_save`
    cycle through their shared grad_fn, which gc cannot see (one leaked pass of buffers per backward)."""
    with set_checkpoint_early_stop(False):
        return checkpoint(fn, *args, use_reentrant=False, **kw)


def low_memory(model) -> bool:
    """`--core.trainer.low-memory` as rendering.ours holds it (`Ours.setup`); False without it."""
    return bool(getattr(getattr(model, "backend", None), "low_memory", False))


def aux_render(model, means, quats, scales, opacities, colors, w2c, K, img_wh, **kw) -> dict:
    """An auxiliary `rasterize` pass on a zero background with the model's kernel knobs, recomputed in the backward
    with `--core.trainer.low-memory`. A requires_grad=False sink: an auxiliary pass must not feed
    `running_stats["xys_grad_norm_acc"]` and skew densification."""
    z = means.new_zeros
    run = recomputed if low_memory(model) else (lambda f, *a, **k: f(*a, **k))
    return run(rasterize, means, quats, scales, opacities, colors, w2c, K, img_wh, z(3), xys=z(means.shape[0], 3),
               **knobs(model, "kernel_size"), **kw)


def accumulate_score(
    means, quats, scales, opacities, w2c, K, img_wh, tau=DEFAULT_TAU,
    kernel_size=DEFAULT_KERNEL_SIZE, sample_range=DEFAULT_SAMPLE_RANGE,
) -> tuple[Tensor, Tensor]:
    """Per-gaussian `(score, peak)`, (N,) each: sum / max over pixels of `Gt_i * Tprev_i` at the
    tau crossing. Forward only; `opacities` are raw (preprocess dilates them as in `rasterize`).
    """
    W, H, cams, opacities = prep_camera(w2c, K, img_wh, opacities)
    if not hasattr(GaussianRasterizer, "accumulate_score"):
        raise RuntimeError("the built ours_stochastic extension has no `accumulate_score`; "
                           "rebuild it with scripts/install.sh")
    settings = make_raster_settings(W, H, cams, kernel_size, torch.zeros(3, device=means.device),
                                    True, sample_range, tau, None)
    return GaussianRasterizer(raster_settings=settings).accumulate_score(
        means3D=means.contiguous(),
        opacities=opacities.contiguous(),
        scales=scales.contiguous(),
        rotations=quats.contiguous(),
        cov3D_precomp=None,
    )


def integrate(
    points, means, quats, scales, opacities, w2c, K, img_wh,
    kernel_size=DEFAULT_KERNEL_SIZE,
) -> tuple[Tensor, Tensor]:
    """`(1 - T(p), inside)` at world points `p` (P,3) seen from one camera. Forward only.

    Where `inside` is False (not observed) the occupancy is exactly 1.0: the kernel zero-inits
    its transmittance buffer. `kernel_size` must match the render's, so this calls `_C`
    directly instead of the wrapper (which hardcodes 0.0).
    """
    W, H, cams, opacities = prep_camera(w2c, K, img_wh, opacities)
    from diff_gaussian_rasterization_ours_stochastic import _C

    if not hasattr(_C, "integrate_gaussians_to_points"):
        raise RuntimeError("the built ours_stochastic extension has no "
                           "`integrate_gaussians_to_points`; rebuild it with scripts/install.sh")
    world_view, full_proj, campos, tanfovx, tanfovy = cams
    empty = torch.Tensor([])
    with torch.no_grad():
        _, transmittance, inside = _C.integrate_gaussians_to_points(
            points.contiguous(), means.contiguous(), opacities.contiguous(),
            scales.contiguous(), quats.contiguous(),
            1.0, empty, empty,  # scale_modifier, cov3D_precomp, view2gaussian_precomp
            world_view, full_proj, tanfovx, tanfovy, float(kernel_size), H, W, campos,
            False, False,  # prefiltered, debug
        )
    return 1.0 - transmittance, inside
