# Attention rebalancing reveals learned dependence on context range in vision transformers

Changing the attention range at inference alters the balance between local and distant evidence learned during training. This repository provides the attention interventions, response prediction code, numerical results and final model weights used to study that effect in semantic segmentation and monocular depth estimation.

## Installation

Use Python 3.9 or later and PyTorch 2.8. For large images, install the CUDA build of PyTorch for your system.

```sh
python -m pip install -e .
```

Prepare the images and labels using the [dataset split instructions](splits/README.md). Download the model bundle from the [weights release](https://github.com/Visional0403/attention-rebalancing/releases/tag/weights-v1) and extract it into the repository root. The [weight index](weights/index.csv) lists the available files.

## Evaluate a model

The following command evaluates the short-trained SegFormer-B0 at its training attention range. It writes one predicted label image per original and computes mIoU from the pooled confusion matrix.

```sh
attention-evaluate \
  --backbone segformer_b0 --dataset uavid \
  --weights weights/segformer_b0/uavid/seed42-short.safetensors \
  --root /path/to/UAVid --split splits/uavid/val.csv \
  --retention 0 --output outputs/uavid-local
```

`--retention 0` reads only the local window. `--retention 1` reads the full input. After expanding the read, returning 40% of the distant share to local features corresponds to `--retention 0.6`. The query-centred window defaults to 512 pixels in segmentation and 224 pixels in depth. Segmentation uses reflected 2,048-pixel input tiles and stitches predictions on the original label grid. Depth uses the native frame and writes predictions in metres.

For endpoint-based selection, replace `--retention 0` with `--select`. This computes the local and full outputs and their network slopes, scores the interpolated predictions on the supplied labelled cohort, and evaluates the selected fraction on that cohort. It also writes the curve scores to `predicted_scores.csv`.

## Time endpoint selection and a sweep

Use `--benchmark` with a short-trained checkpoint and the matching complete validation split. For example:

```sh
attention-evaluate \
  --backbone hiera_tiny --dataset nyu_depth_v2 \
  --weights weights/hiera_tiny/nyu_depth_v2/seed42-short.safetensors \
  --root /path/to/nyu-depth-png --split splits/nyu_depth_v2/val.csv \
  --benchmark --output outputs/hiera-nyu-benchmark
```

The command times selection with direct verification and an 11-point sweep. It writes scores, elapsed times and configuration fractions to `benchmark.json`, and stores full-image prediction arrays under `endpoints/`, `selection/` and `scan/`. See the [experiment guide](docs/experiments.md#inference-configuration-selection) for the timing scope.

## Repository contents

| Directory | Contents |
|---|---|
| `src/attention_rebalancing/` | Attention redistribution, model forwards, response prediction, evaluation and diagnostic interventions |
| `configs/` | Study settings and calibrated intervention parameters |
| `splits/` | The training and validation image lists used in the study |
| `results/` | Numerical source data for the six main figures |
| `weights/` | Index and usage terms for the final model tensors |

The [experiment guide](docs/experiments.md) maps each result to its data and implementation. See the [results index](results/README.md) for units and evaluation scope.

The models use the SegFormer, DeiT-Tiny, Hiera-Tiny and DINOv2-L backbones. SegFormer and Hiera use the Transformers implementations. The dataset providers distribute the original images and labels.

The source code in this repository is available under the [Apache License 2.0](LICENSE). The model tensors carry [model-specific terms](weights/README.md#model-terms).
