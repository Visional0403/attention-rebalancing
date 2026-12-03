# Paper source data

These CSV files provide the numerical data for the six main figures of
*Attention rebalancing reveals learned dependence on context range in vision
transformers*. Each file contains a header and can be read without the model
checkpoints. Schematics and example images have no corresponding numeric rows.

| Figure | Files | Contents |
| --- | --- | --- |
| 1 | `figure1_scores.csv` | Crop-size and attention-range crossover scores, including intermediate ranges and the individual seeds behind the endpoint whiskers. |
| 2 | `figure2_transfer.csv`, `figure2_shared_caps.csv` | Both directions of attention transfer for seven model–dataset pairs, temperature-only scores expressed as recovery, aligned and displaced controls, and the three-seed cap comparison where available. |
| 3 | `figure3_bounds.csv`, `figure3_forecasts.csv`, `figure3_forecast_errors.csv`, `figure3_output_interpolation.csv` | Strict score-difference intervals and centre measurements, predicted and observed scores at the held-out strengths, equal-anchor forecast errors, and the DDAD output interpolation control. |
| 4 | `figure4_reading_preference.csv`, `figure4_source_influence.csv`, `figure4_training_interventions.csv` | Reading preference during training, paired changes in local and distant influence after branching, and final score differences for the training interventions. |
| 5 | `figure5_crossover_scores.csv`, `figure5_exposure_scores.csv`, `figure5_prediction_movement.csv`, `figure5_message_rescaling.csv` | Endpoint scores, partial transfer and short-range exposure scores, the decomposition of prediction movement, and message-rescaling controls. |
| 6 | `figure6_ranking_scores.csv`, `figure6_ranking_decisions.csv`, `figure6_selection_curves.csv`, `figure6_selection_choices.csv`, `figure6_timing.csv` | Configuration ranking, the full 129-point prediction curves, measured 11-point sweep scores, directly evaluated choices, and the timing comparison. |

## Units and evaluation cohorts

- Scores reported as `mIoU_percent` are on a 0–100 scale. `pp` denotes
  percentage points. `AbsRel` is a dimensionless absolute relative error.
  `mae_m` is mean absolute error in metres and `MAE_mm` is in millimetres.
  Seed ranges are minima and maxima over the supplied seeds. Fields labelled
  `bootstrap_95` or `gain_95` contain paired 95% confidence intervals.
- Complete original-image cohorts contain 70 UAVid images, 160 DeepGlobe
  images, 654 NYU Depth V2 images or 215 DDAD front-camera frames. Their
  valid-pixel counts are 597,196,800, 958,807,097, 200,908,800 and 5,192,728,
  respectively. Figure 1c scores the common central UAVid strip. Figure 1
  records that scope separately.
- In Figures 1 and 5, short and long attention use 512- and 2,048-pixel
  supports for segmentation and 224-pixel and full-frame supports for depth.
  The depth masks on Hiera change its normally global attention blocks. The
  positive score values in Figure 1g–k correspond to bars on either side of
  zero, with long-trained bars displayed below the baseline.
- Figure 2 defines recovery relative to each fixed model's own range-switch
  loss on the complete cohort. Zero is the mismatched reference and 100 is
  the size of the original loss. Recovery may exceed 100 or fall below zero.
  For query-specific transfer, a fraction `t` towards training retains
  `1 - t` of the original distant weight after expansion and `t` after
  restriction. The cap columns use their calibration targets. The
  temperature-only rows have no transfer target.
  The aligned and displaced controls include seeds 0, 1 and 42 for
  SegFormer-B0 on UAVid and DeiT-Tiny on NYU, at 50% and 80% transfer
  in both directions.
- Figure 3 compares four held-out strengths using common anchors at 0, 0.5
  and 1. Forecast samples are central 512-pixel squares in 14 SegFormer–UAVid,
  seven DeiT–UAVid and 14 DeepGlobe inputs, and valid pixels on 24 DeiT–NYU,
  20 Hiera–NYU, 24 DINOv2-L–NYU and 18 DDAD originals. The separate output
  interpolation comparison uses all 215 DDAD front-camera images. The score
  bounds apply to a final-block intervention at fixed upstream states. Each
  share-transfer bound uses four 64 × 64 regions and the local-gain bound
  uses two 128 × 128 UAVid regions. Bounds and centre scores are for
  higher minus lower strength. `cut` denotes Hermite with the feedback
  term removed and `spline` denotes natural cubic interpolation.
- In Figure 4, positive reading preference favours the short read. Influence
  contrasts are switched minus continued training and use 21 UAVid regions
  or 32 NYU originals. The intervention losses use 70 UAVid originals at
  1,600 updates and 32 NYU originals at 200 updates. The error and backward
  columns state the actual ranges for each intervention.
  `reference_training_range` gives the range used for both operations in
  the matching reference. This is the new range for crossed interventions
  and the long range for the distant-gradient cut.
- Figure 5 scores partial transfer and the exposure schedules on 14 UAVid
  regions or 32 NYU originals. Output-movement components are measured on
  those same cohort sizes. The spatial-rescaling comparison uses 14
  diagnostic inputs per pair and normalises gains by the larger of the
  two fixed models' range-switch losses.
- Figure 6 uses six model–dataset pairs and full labelled cohorts in every
  comparison. Ranking uses the measured smaller and larger neighbourhoods
  and full attention. It adds predicted scores at 25%, 50% and 75%
  retention outside the smaller neighbourhood. The two window widths are
  768 and 1,536 pixels for segmentation and 288 and 400 for depth. Continuous
  selection uses a 512-pixel window for segmentation and a 224-pixel
  window for depth. Selection time includes endpoint evaluation, slope
  propagation, scoring the curves and direct verification of the selected
  share. The scan evaluates 11 strengths. Speedup is scan time divided by
  selection time. Every scan time is a continuous end-to-end measurement
  over all 11 strengths.
