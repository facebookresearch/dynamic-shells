# Method: terms, weights and flags

What Dynamic Shells adds to its two inputs, every term with its weight on each, the settings that are not weights,
and how the stages run. The weights are those of [`configs/recipe.yaml`](../configs/recipe.yaml); each is a
command-line flag of `scripts.train`. Back to the [README](../README.md).

## Overview

Shape of Motion (SoM) reconstructs a dynamic scene from one video as canonical 3D Gaussians driven by a few SE(3)
motion bases; Dynamic 3D Gaussians (D3DGS) tracks a multi-view capture with one set of Gaussians per frame. Both
render well, but their Gaussians do not describe a surface. Dynamic Shells keeps each input's motion model and makes
the Gaussians carry a surface:

- **Thin shells.** Gaussian Wrapping's τ-isosurface rasterizer puts depth where transmittance crosses τ and renders
  normals; a 3D low-pass filter keeps it alias-free. The isosurface loss makes the depths of two isosurfaces
  τ₁ < τ₂ agree, so the Gaussians form a thin shell, and transmittance pruning removes those that absorb almost no
  light. Depth-normal consistency and a learned per-Gaussian normal field orient the shell.
- **A mesh in the loop.** Pivots (each Gaussian's centre and a point along its normal) are tetrahedralized, and the
  tetrahedra are marched at a learned occupancy every step and posed to each frame. The mesh's depth and normals are
  held to the render's, and on one video to the monocular priors.
- **Persistent components.** Each rebuild tears the surface where an edge stretches past κ times its pivots' scales
  in some frame, and triangulates each component on its own, so no face joins parts that move apart.
- **Shell regularizers on every tetrahedron.** The tetrahedra stay well shaped and the right way out, canonical and
  posed (L_tet, L_inv), the mesh stays smooth (L_lap) and moves as rigidly as possible between frames (L_arap), and
  edges of the pivot graph keep their length (L_edge).
- **The frozen shell.** After 5/6 of the schedule the tetrahedralization and its components are fixed: the small
  components (under 50 faces) leave the shell once, and the last phase, 1.5 times as long, trains the Gaussians,
  occupancy and motion on that one connectivity. The final mesh is the live mesh of that shell, posed to every frame.

On D3DGS, the tracker fits frame 0 (from Gaussian Wrapping's fit of that frame) and then each frame from the last,
with the shell terms; the fit then trains every frame jointly, our SoM training loop on their state, with the same
terms but the monocular priors.

## Losses

$$\mathcal{L} = \mathcal{L}_{\text{input}} + \sum_k \lambda_k \mathcal{L}_k$$

$\mathcal{L}_{\text{input}}$ is the input's own loss, unchanged. On SoM: RGB (1), mask (1), disparity (0.5) and its
gradient (1) against the monocular depth, 2D tracks (2) and their disparity (0.1), smooth motion bases (0.1) and
tracks (2), velocity along the view ray (1) and scale variance (0.01). On D3DGS: their `get_loss`, an L1 + SSIM
mix on the exposure-corrected render and on a segmentation render, and from frame 1 their kNN rigidity, rotation and
isometry terms, the floor term and the background held to frame 0.

Ours, with $D$ and $\hat n$ the render's τ-isosurface depth and normal, $n_D$ the normal of $D$, and each mean over
the pixels where both sides are defined. A dash is a term off on that input; the tracker's weights are in the
recipe's `d3dgs.track` section.

| term | definition | λ SoM | λ D3DGS | flag |
|---|---|:-:|:-:|---|
| $\mathcal{L}_{iso}$ | $\mathrm{mean}_p\,\lvert D_{\tau_1} - D_{\tau_2} \rvert\, c$, $\tau_1 < \tau_2$ drawn per pixel in [0.1, 0.95], $c$ turning the depth gap into a thickness along the normal | 0.05 | 0.05 | `--geometry.isosurface.w` |
| $\mathcal{L}_{dn}$ | $\mathrm{mean}_p\,(1 - \langle \hat n, n_D \rangle)$ | 0.05 | 0.05 | `--geometry.depth-normal.w` |
| $\mathcal{L}_{nf}$ | $\mathrm{mean}_p\,(1 - \langle N, n_D \rangle)$, $N$ the render of each Gaussian's learned normal (unnormalised: its confidence is learned too) | 0.05 | 0.05 | `--geometry.normal-field.w` |
| $\mathcal{L}_{np}$ | $\mathrm{mean}_p\,(1 - \langle n_D, n_{prior} \rangle)$, $n_{prior}$ the normals of the monocular depth | 0.05 | – | `--geometry.normal-prior.w` |
| $\mathcal{L}_{md}$ | $\mathrm{mean}_p \log(1 + \lvert D_{mesh} - D \rvert)$ | 0.0125 | 0.05 | `--mesh.depth-normal.w-depth` |
| $\mathcal{L}_{mn}$ | $\mathrm{mean}_p\,(1 - \lvert\langle n_{mesh}, n_D \rangle\rvert)$ | 0.0125 | 0.05 | `--mesh.depth-normal.w-normal` |
| $\mathcal{L}_{mdisp}$ | $\lvert 1/D_{mesh} - 1/D_{mono} \rvert_1$ where the mesh draws, 98th-percentile trim | 0.125 | – | `--mesh.prior-depth.w` |
| $\mathcal{L}_{mnp}$ | $\mathrm{mean}_p\,(1 - \langle n_{mesh}, n_{prior} \rangle)$ where the mesh draws | 0.0125 | – | `--mesh.prior-normal.w` |
| $\mathcal{L}_{edge}$ | over the pivot-graph edges, $\ell_e$ the posed length and $b_e$ the two pivots' summed scales: `persist`, the hinge $\mathrm{mean}_e \max_t \mathrm{relu}(\ell_e - \kappa b_e) / b_e$, $\kappa = 1$ (the tearing tolerance) | 0.1 | 0.1 | `--rigidity.rigid-edge.w` |
| $\mathcal{L}_{tet}$ | $\mathrm{mean}\,E(S)$, $E(S) = \mathrm{tr}(S^\top S) / h(\det S)^{2/3} - 3$ on each tet scaled to unit RMS edge, $S$ the map from the regular tet onto it and $h(s) = (s + \sqrt{s^2 + 4\delta^2})/2$: canonical tets | 0.025 | 0.1 | `--mesh.canonical.w-shape` |
| | the same over the moving tets posed at each frame | 0.0025 | 0.01 | `--mesh.posed.w-shape` |
| | $\mathrm{mean}\,\log(h(\det J))^2$, $J$ a moving tet's Jacobian from canonical to posed: neither squashed nor inflated | 0.0025 | 0.01 | `--mesh.motion.w-volume` |
| $\mathcal{L}_{inv}$ | $\mathrm{mean}\,\mathrm{relu}(\epsilon - \det J)$, $\epsilon = 0.5$, over the moving tets the surface crosses | 0.05 | 1 | `--mesh.jacobian.w-inversion` |
| $\mathcal{L}_{lap}$ | $\mathrm{mean}_i \lVert L v_i \rVert$, the uniform Laplacian of the posed mesh | 0.025 | 0.1 | `--mesh.laplacian.w` |
| $\mathcal{L}_{arap}$ | the as-rigid-as-possible energy of the posed mesh's edges against the previous and next frames | 0.25 | 1 | `--mesh.temporal-arap.w` |
| $\mathcal{L}_{bg}$ | $\sum_i \mathrm{relu}(\log s_i - \log s^0_i - \log k)^2$ over the background Gaussians whose transmittance peak over every training view is below 0.05 at fit start, $s_i$ the largest scale, $s^0_i$ its fit-start value, $k = 1$: the background the training cameras barely see does not grow into a veil over the held-out ones | – | 0.01 | `--bg-growth-w` |

Transmittance pruning (`--particle-control.prune.mode frac`) is not a loss: a round removes the 5% of Gaussians whose
transmittance-weighted contribution, summed over the training rays, is smallest. On Shape of Motion the rounds come
after densification (`--particle-control.prune.after-densify`: at 25, 57.5 and 92.5% of the way from its end to the
freeze); on the D3DGS fit, at each density-control round. Nothing is removed after the freeze.

**What each term reads.** The τ-isosurface terms need `--rendering.ours.on`; any `--mesh.*` weight turns on the mesh
in the loop (`milo`); $\mathcal{L}_{edge}$ builds the canonical pivot graph. The tet terms read every tetrahedron, and
the occupancy carve every cached frame.

**Views.** On SoM the isosurface, normal-field and mesh terms use the 8 views of each batch; on D3DGS one view per
step, as its batch.

## Schedule

| | SoM | D3DGS fit |
|---|---|---|
| `num-epochs` | 600 | 120 |
| density control | the first 150 epochs | the first 10 epochs |
| the shell freezes at epoch | 500 (5/6) | 100 (5/6) |
| frozen phase | 150 epochs (1.5 × 100) | 30 epochs (1.5 × 20) |
| total | 650 epochs | 130 epochs |

The mesh is in the loop from the first step and rebuilt every 500 steps until the freeze; its depth and normal terms
start once density control is over. The D3DGS tracker starts from Gaussian Wrapping's fit of frame 0: 5,000
iterations there (`--gw0-adapt-iters`; its means, rotations and scales fixed, our terms from iteration 0, the mesh from
iteration 3,000), then per later frame 2,000 iterations of their loss alone and 2,000 with our terms
(`--module-iters`); its shell freezes after frame 0. On Shape of Motion, the isosurface loss starts with the mesh's
depth and normal terms, once density control is over (its 150 epochs); the transmittance-prune rounds start when
densification ends, at min(150 epochs × steps per epoch, Shape of Motion's `stop_control_steps` = 4,000), which comes
first on long sequences.

## Settings that are not weights

| setting | effect |
|---|---|
| `--rendering.ours.on`, `--rendering.mip.on` | the τ-isosurface rasterizer and its 3D low-pass filter |
| `--core.robust.on` | a floor on Gaussian scales and a scrub of non-finite gradients |
| `--milo.cluster-tolerance 1.0` | κ: one Delaunay per persistent component |
| `--milo.split-fg-bg separate` | no tetrahedron joins the moving foreground to the static background |
| `--milo.carve-fix` | a short scene's first carve waits for its own frames, and a rebuild that clustered nothing is redone at the next carve |
| `--milo.cluster-min-faces 50` | at the freeze, components under 50 faces leave the shell (mesh only) |
| `--core.trainer.freeze-shell-after`, `--core.trainer.frozen-scale` | when the shell freezes, and the frozen phase's length |
| `--optim.densify-xys-grad-threshold 9e-5` | SoM's densification gate, in the τ rasterizer's pixel units |
| `--tracks.half-pixel.on` | half-pixel-correct 2D track targets (SoM) |

### Every module

Generated from the module registry and the recipe: each module's flags with their
defaults, where it runs, and what the recipe sets on each input (`–`: nothing). The registry holds
<!-- gen_docs:terms -->25<!-- /gen_docs:terms --> weighted terms, the input's own included.

<!-- gen_docs:flags -->
| module | runs on | flags (default) | method: SoM · refine · tracker | what |
|---|---|---|---|---|
| `--core.robust.*` | som, d3dgs | `on` false | `on` · `on` · `on` | scale floor + non-finite grad scrub |
| `--core.trainer.*` | som, d3dgs | `seed` 42<br>`checkpoint-every` 200<br>`control-epochs` 0<br>`detect-anomaly` false<br>`freeze-shell-after` 0.8333333<br>`frozen-scale` 1.5<br>`low-memory` false | `control-epochs` 150 · `control-epochs` 10 · `frozen-scale` 1.0 | seed, checkpoint cadence, density-control window, frozen-shell phase, low-memory backward, anomaly detection, final save, code backup, run lock and warm start from an init run |
| `--geometry.depth-normal.*` | som, d3dgs | `w` 0.0 | `w` 0.05 · `w` 0.05 · `w` 0.05 | depth-normal consistency |
| `--geometry.isosurface.*` | som, d3dgs | `w` 0.0<br>`num-views` 1<br>`tau-lo` 0.1<br>`tau-hi` 0.95<br>`min-gap` 0.001<br>`cos-min` 0.5<br>`after-control` false | `after-control`, `cos-min` 0.0, `num-views` 8, `w` 0.05 · `cos-min` 0.0, `w` 0.05 · `cos-min` 0.0, `w` 0.05 | isosurface gap |
| `--geometry.normal-field.*` | som, d3dgs | `w` 0.0<br>`num-views` 1 | `num-views` 8, `w` 0.05 · `w` 0.05 · `w` 0.05 | learned normal field |
| `--geometry.normal-prior.*` | som | `w` 0.0 | `w` 0.05 · – · – | depth-normal vs an external normal prior (Lotus, else mono depth) |
| `--mesh.canonical.*` | som, d3dgs | `w-shape` 0.0<br>`scope` all | `w-shape` 0.025 · `scope` fg, `w-shape` 0.1 · `w-shape` 0.1 | canonical tet shape |
| `--mesh.depth-normal.*` | som, d3dgs | `w-depth` 0.0<br>`w-normal` 0.0 | `w-depth` 0.0125, `w-normal` 0.0125 · `w-depth` 0.05, `w-normal` 0.05 · `w-depth` 0.05, `w-normal` 0.05 | mesh-in-loop depth / mesh-in-loop normal |
| `--mesh.jacobian.*` | som, d3dgs | `w-inversion` 0.0<br>`eps` 0.5 | `w-inversion` 0.05 · `w-inversion` 1.0 · `w-inversion` 1.0 | tet inversion |
| `--mesh.laplacian.*` | som, d3dgs | `w` 0.0 | `w` 0.025 · `w` 0.1 · `w` 0.1 | mesh Laplacian |
| `--mesh.motion.*` | som, d3dgs | `w-volume` 0.0 | `w-volume` 0.0025 · `w-volume` 0.01 · `w-volume` 0.01 | motion volume |
| `--mesh.posed.*` | som, d3dgs | `w-shape` 0.0 | `w-shape` 0.0025 · `w-shape` 0.01 · `w-shape` 0.01 | posed tet shape |
| `--mesh.prior-depth.*` | som | `w` 0.0<br>`quantile` 0.98 | `w` 0.125 · – · – | mesh depth vs the mono depth prior |
| `--mesh.prior-normal.*` | som | `w` 0.0 | `w` 0.0125 · – · – | mesh face normal vs an external normal prior (Lotus, else mono depth) |
| `--mesh.temporal-arap.*` | som, d3dgs.refine | `w` 0.0<br>`slide` true | `no-slide`, `w` 0.25 · `no-slide`, `w` 1.0 · – | mesh ARAP between frames |
| `--milo.*` | som, d3dgs | `num-views` 1<br>`n-pivots` 2<br>`std-factor` 3.0<br>`rebuild-every` 500<br>`reanchor-every` 500<br>`reanchor-ema` 0.9<br>`min-carve-frames` 32<br>`cluster-tolerance` 1.0<br>`cluster-stride` 8<br>`carve-fix` false<br>`cluster-min-faces` 0<br>`split-fg-bg` off<br>`tear-frames` all<br>`freeze-clusters` false | `carve-fix`, `cluster-min-faces` 50, `cluster-stride` 1, `num-views` 8, `split-fg-bg` separate · `carve-fix`, `cluster-min-faces` 50, `split-fg-bg` separate · `carve-fix`, `cluster-min-faces` 50, `min-carve-frames` 1, `split-fg-bg` separate | MILo mesh in the loop: pivots, canonical tets, per-view posing (+ occupancy/carve, live.npz) |
| `--particle-control.cap.*` | som | `max-gaussians` 0 |  | Gaussian cap |
| `--particle-control.prune.*` | som, d3dgs.refine | `mode` off<br>`frac` 0.05<br>`after-densify` false<br>`after-densify-at` 0.25,0.575,0.925 | `after-densify`, `mode` frac · `mode` frac · – | transmittance prune |
| `--rendering.mip.*` | som, d3dgs | `on` false | `on` · `on` · `on` | 3D mip filter |
| `--rendering.ours.*` | som, d3dgs | `on` false<br>`tau` 0.5<br>`kernel-size` 0.3 | `on` · `on` · `on` | ours tau-isosurface backend |
| `--rigidity.rigid-edge.*` | som, d3dgs | `w` 0.0<br>`mode` persist<br>`kappa` 1.0 | `w` 0.1 · `w` 0.1 · `w` 0.1 | pivot-graph edge rigidity |
| `--shared.pivot-graph.*` | som, d3dgs | `n-pivots` 2<br>`std-factor` 3.0<br>`split-fg-bg` off | `split-fg-bg` separate · `split-fg-bg` separate · `split-fg-bg` separate | canonical pivot graph |
| `--tracks.half-pixel.*` | som | `on` false | `on` · – · – | half-pixel track target (principal-point frame -> pixel indices) |
<!-- /gen_docs:flags -->
