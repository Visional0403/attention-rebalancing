# Experiment guide

## Context range

The controlled-read comparisons evaluate the same complete images under two attention ranges. Use the fixed-input checkpoint for the specified training condition and evaluate it at retained fractions 0 and 1. The crop-size comparisons use the separate crop-trained weights and their own reported evaluation support. The corresponding source scores are in `results/figure1_scores.csv`.

## Attention rebalancing

`attention.py` reads local and full attention from the same activations and interpolates their outputs. In the expansion experiments, a transfer of size `t` towards the training range retains `1 - t` of the original distant share. In the restriction experiments it retains `t`.

For the shared control, `--cap c` removes `min(c, beta)` from the live full-read distant share `beta`. On restriction, the cap is calibrated for the complementary removal fraction. The network-wide caps for seed 42 and the 50% and 80% targets are in `configs/network_caps.csv`. Use the matching checkpoint and input cohort. The displacement control supplies the distant messages and shares from an aligned pass and shifts messages on the query grid while preserving their destination norms. The temperature control applies `--temperature` at the mismatched endpoint.

## Response prediction

`response.py` computes whole-network output slopes, cubic Hermite predictions and endpoint-based selection. For the held-out-strength comparison use anchors at 0, 0.5 and 1. Apply the scoring rule to the interpolated logits or decoded depths. `cut_feedback` in the attention read stops the slope through the change in the attention correction while retaining the same forward outputs. The score enclosure function in `diagnostics.py` converts supplied class-logit intervals to guaranteed and possible correct or changed counts.

The final-block certificates, plotted slopes and output-interpolation comparison are available in the Figure 3 tables in `results/`.

## Training effects

`diagnostics.py` provides the crossed error and backward-route operation, the distant-gradient cut, and update-norm matching. The four combinations use the short or full read to calculate the error and the short or full route to propagate it. The matched update rule rescales the parameter step after the optimiser update. The training comparisons and measured influence trajectories are in the Figure 4 tables.

The same module provides relative projected-message magnitude matching for the mixed-training comparison. Each model retains its original change direction. The Figure 5 tables include fixed- and mixed-trained endpoint scores, equal-magnitude response results and the spatial-control comparison.

## Inference configuration selection

The `--select` command uses 129 equally spaced fractions and verifies the selected fraction by direct evaluation. The six-candidate ranking combines three measured configurations with three predicted retained fractions. The ranking data, selected fractions, full scans and elapsed times reported in the paper are in the Figure 6 tables.

The local derivative groups nearby queries and gathers the union of their keys and values. A per-query mask preserves each original window, including in Hiera's native token order. The full derivative converts keys, values and their derivatives to FP32 once per read and reuses them across query chunks. Curve scores are computed in batches of two strengths for segmentation and eight for depth.

`--benchmark` includes reading images and labels, forward passes, scoring and writing full-resolution compressed predictions in both wall-clock measurements. Selection also includes both endpoint slopes and all 129 predicted scores. Model loading and warm-up are outside the timed intervals. The sweep measures the 11 fractions from 0 to 1 in steps of 0.1. For the paper's protocol, use the complete labelled split and the default window (512 pixels for segmentation, 224 for depth). Both arms use BF16 forward autocasting on CUDA with TF32 disabled. `results/figure6_timing.csv` gives the measurements on an RTX 4070 Laptop GPU. The distributed implementation uses the same attention and scoring procedure, with the timings depending on the hardware, decoder implementation and storage.
