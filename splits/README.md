# Dataset splits

Each dataset directory contains `train.csv` and `val.csv` with `id`, `rgb`, and `target` columns. Interpret the two file paths relative to the dataset root listed below. Use the original image and target files at their native dimensions.

| Directory | Train | Validation | Dataset root and target encoding |
| --- | ---: | ---: | --- |
| `uavid` | 200 | 70 | Extract [UAVid v1.5](https://uavid.nl/) and point `--root` to the directory containing `train/` and `val/`. Targets are RGB palette PNGs. |
| `deepglobe` | 643 | 160 | Use the 803 labelled [DeepGlobe Land Cover](https://deepglobe.org/resources.html) pairs. Point `--root` to the directory containing their `_sat.jpg` images and `_mask.png` targets. Black target pixels are unlabelled. |
| `nyu_depth_v2` | 795 | 654 | Extract the [NYU Depth V2 PNG package](https://github.com/ultralytics/assets/releases/download/v0.0.0/nyu-depth-png.zip). Point `--root` to `nyu-depth-png/`, which contains `images/` and `depth/`. Depth PNGs store integer millimetres. Valid targets span 100 to 10,000 mm, inclusive. |
| `ddad` | 4,595 | 215 | Extract the listed frames and projected depth maps from the [TRI DDAD native archive](https://github.com/TRI-ML/DDAD#how-to-use). Point `--root` to the directory containing the numbered scenes. Use the [iDisc front-camera roster and preparation guide](https://github.com/SysCV/idisc/blob/main/docs/DATA.md#ddad) to locate corresponding frames. The CSV paths use native `CAMERA_01` JPEGs and the LiDAR projection NPZs at `projected/depth_1216_1936/lidar/CAMERA_01/`. Each NPZ stores a `depth` array in metres. Valid targets are finite and span 0.1 to 250 m, inclusive. |

## Diagnostic and calibration inputs

[`diagnostic_views.csv`](diagnostic_views.csv) records the image IDs and input or scoring rectangles for the main diagnostic and calibration subsets. Join `image_id` to the `id` in the matching dataset's `train.csv` or `val.csv`. Coordinates use the original image, with zero-based `x` (column) and `y` (row) at the top left. A rectangle is specified by its top-left coordinate, width and height in pixels. Blank input coordinates denote the native frame. Blank score coordinates denote every valid pixel of the input for score-based comparisons. Attention-cap calibration samples a regular 10×10 grid of query positions in each block and does not use labels.

The `Within-region temperature` rows for DeiT-Tiny and the `Output interpolation` rows for Hiera-Tiny identify the same 32 NYU validation images. Full-cohort comparisons use the dataset's `val.csv` directly.
