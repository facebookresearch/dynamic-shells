# iPhone (DyCheck) and NVIDIA Dynamic Scenes

The monocular video benchmarks, used exactly as Shape of Motion distributes them: we do not process them further.
Back to [Data](../data.md).

**Terms.** We redistribute none of this data. The iPhone captures are DyCheck's and the NVIDIA Dynamic Scenes are
NVIDIA's (Yoon et al. 2020), each under its own terms: see [DyCheck](https://github.com/KAIR-BAIR/dycheck) and the
[NVIDIA dataset page](https://research.nvidia.com/publication/2020-06_novel-view-synthesis-dynamic-scenes-globally-coherent-depths).
Shape of Motion's preprocessed copies follow them.

## Download

| dataset | source | our scenes |
|---|---|---|
| iPhone | Shape of Motion's [preprocessed iPhone data](https://drive.google.com/drive/folders/1xJaFS_3027crk7u36cue7BseAX80abRe), built on [DyCheck](https://github.com/KAIR-BAIR/dycheck)'s iPhone captures | 12: apple, backpack, block, creeper, handwavy, haru-sit, mochi-high-five, paper-windmill, pillow, spin, sriracha-tree, teddy |
| NVIDIA | Shape of Motion's [preprocessed NVIDIA Dynamic Scenes](https://drive.google.com/drive/folders/1xzn-Mu_jyr-JTsrERRU-Mh2hQ-NWdfv8) | 7: Balloon1, Balloon2, Jumping, Playground, Skating, Truck, Umbrella |

Unpack one directory per scene into `data/iphone/<scene>/` and `data/nvidia/<scene>/` (or under `$DS_DATA`), as
distributed. [`configs/datasets.yaml`](../../configs/datasets.yaml) lists the scenes.

## What a scene holds and what reads it

iPhone, at 1x (720 x 960 pixels):

| files | from | read by |
|---|---|---|
| `rgb/1x/`, `camera/`, `splits/{train,val}.json`, `dataset.json`, `metadata.json`, `scene.json` | DyCheck | training (the train camera), evaluation (the held-out cameras of `splits/val.json`) |
| `covisible/`, `flow3d_preprocessed/covisible/1x/val/` | DyCheck, Shape of Motion | the held-out views' scoring mask |
| `keypoint/` | DyCheck | keypoint EPE / AJ (Shape of Motion's `scripts/evaluate_iphone.py`) |
| `depth/1x/` | DyCheck: the iPhone LiDAR, metric z | the LiDAR evaluation only; no method trains on it |
| `flow3d_preprocessed/colmap/` | Shape of Motion: refined COLMAP cameras | the dataset world every evaluation works in |
| `flow3d_preprocessed/track_anything/1x/` | Shape of Motion: foreground masks | training, the foreground ("masked") metrics |
| `flow3d_preprocessed/depth_anything/`, `flow3d_preprocessed/aligned_depth_anything_colmap/1x/` | Shape of Motion: monocular depth, aligned to COLMAP | training; the LiDAR table's input-depth reference row |
| `flow3d_preprocessed/2d_tracks/` | Shape of Motion: 2D tracks | training |

NVIDIA holds the same layout at 2x (`rgb/2x/`, `flow3d_preprocessed/{track_anything,covisible}/2x/`, `camera/`,
`splits/`); it has no keypoints and no LiDAR.

## Protocols

- iPhone (`som-iphone`): the held-out cameras of `splits/val.json`, scored on their covisible pixels, with
  Shape of Motion's metric classes (masked PSNR, SSIM, LPIPS-Alex); tracking = DyCheck's keypoints. The main table's
  iPhone cells use apple, block, paper-windmill, spin and teddy; its whole-image cells leave out paper-windmill.
- NVIDIA (`som-nvidia`): the held-out cameras of `splits/val.json`, covisible pixels. The main table's masked
  cells leave out Skating.
- LiDAR (the supplementary LiDAR table): every training frame of the five iPhone scenes above against `depth/1x/`
  (`python -m scripts.evaluate lidar`, [reproduce.md](../reproduce.md#other-paper-evaluations)).
