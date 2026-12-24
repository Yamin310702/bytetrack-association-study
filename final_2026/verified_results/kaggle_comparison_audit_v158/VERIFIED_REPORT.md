# Verified Kaggle final comparison

The uploaded study completed: 2,787 full frames across MOT17-04/05/11; official tracker plus three Combined seeds; four balanced paired performance repeats on the same single T4. Independent local file/cache/trace checks passed. No new GPU experiment was run for this audit.

The primary seed was fixed as 20261203. These development results show better IDF1/HOTA and lower FN, with higher FP/IDSW/fragmentation, latency and memory. They do not establish overall superiority over ByteTrack or the paper's original benchmark.

## Primary accuracy and resource comparison

| metric | official | Combined | delta | relative_change_pct | unit |
|---|---|---|---|---|---|
| FN | 28557.000 | 24519.000 | -4038.000 | -14.140 | count |
| FP | 2579.000 | 4299.000 | 1720.000 | 66.693 | count |
| IDSW | 127.000 | 132.000 | 5.000 | 3.937 | count |
| Frag | 299.000 | 496.000 | 197.000 | 65.886 | count |
| IDF1 | 59.164 | 64.914 | 5.750 | 9.719 | points |
| HOTA | 46.999 | 52.066 | 5.067 | 10.781 | points |
| pipeline | 29.540 | 122.641 | 93.101 | 315.167 | ms/frame |
| effective_FPS | 33.852 | 8.154 | -25.698 | -75.913 | frames/s |
| sampled_RSS | 1425.331 | 1740.983 | 315.652 | 22.146 | MiB |
| CUDA_allocated | 35.691 | 288.556 | 252.865 | 708.486 | MiB |
| CUDA_reserved | 58.000 | 354.000 | 296.000 | 510.345 | MiB |

Pipeline values are the arithmetic mean of four warmed, frame-weighted per-run means. Effective FPS is 1000 divided by that mean latency. Combined is 4.15 times as slow in every paired repeat; all three scenes are slower. OSNet appearance extraction takes about 57.9% of its mean pipeline time. This profile identifies the main extra cost; it does not prove a particular future optimization will preserve accuracy.

Memory values are the mean of the four per-run maximum samples/peaks. RSS is process RAM and includes the common harness/cache. CUDA allocated/reserved excludes total driver/context VRAM and is not total device memory. Four repetitions are descriptive consistency, not a significance claim. Do not pool resource values with earlier Colab sessions.

## Seed robustness

All three Combined seeds improve IDF1 and HOTA but have more IDSW than official127: IDSW[128, 131, 132]. Combined IDF1 mean/sample SD is 65.428 ± 0.485; HOTA 52.369 ± 0.285. These are training-seed summaries, separate from performance repeats.

## Position error, with paired coverage

| method | kind | n | mean_l2_px | rmse_l2_px | mean_l2_diag_pct |
|---|---|---|---|---|---|
| Official_ByteTrack | output_common_target | 34460 | 9.748 | 15.250 | 0.542 |
| Combined_s20261203 | output_common_target | 34460 | 9.706 | 15.245 | 0.541 |
| Official_ByteTrack | prior_common_target | 35552 | 11.182 | 17.645 | 0.643 |
| Combined_s20261203 | prior_common_target | 35552 | 10.883 | 17.062 | 0.624 |
| Official_ByteTrack | prior_common_same_source | 34967 | 10.900 | 17.026 | 0.624 |
| Combined_s20261203 | prior_common_same_source | 34967 | 10.740 | 16.762 | 0.614 |

Output localization is almost unchanged on34,460 common native-matched GT/frame targets. On34,967 common prior targets with the same source observation frame, mean center error is10.900→10.740pixels (about1.47%lower), with RMSE17.026→16.762pixels. The image-diagonal-normalized mean is0.6243%→0.6137%. This is a modest system-level change, not proof that the learned motion head alone beats an identical-state Kalman filter. Combined uses current-image features, so this is not blind future forecasting.

Coverage differs. Official output TP35,353/63,910 (55.317%); Combined39,391/63,910 (61.635%). Comparing each method's own accepted targets instead gives mean output error10.005→10.165pixels, because the sets differ. Do not present only matched error without counts and common-target conditions. Qualified prior coverage is57.426%official versus64.162%Combined; source-GT exclusions, target-GT exclusions and duplicate selection remain in the original tables.

Strict common-source priors are mostly one-frame own-Kalman estimates (34,397/34,967); do not attribute that aggregate to the MLP. There are181 current-visual-motion cases in the2–4observation-gap group and40 in5–15. In those matched system subsets, mean error20.697→18.569pixels and25.333→20.918pixels respectively. Those conditional, small subsets do not isolate the motion head or establish general occlusion recovery.

## Scene-level caution

Primary scene04 has IDSW65→74; scene05 improves46→41; scene11 worsens16→17. Thus the total+5 comes from+9−5+1. IDF1/HOTA and FN improve in all three scenes; FP and Frag worsen in all three. Scene04 is the main performance cost (about206ms/frame Combined), with appearance extraction about134.6ms/frame. Avoid claiming universal ID-switch improvement.

## Suggested final-paper conclusion

“Using exactly identical frozen YOLO detections on three MOT17 development scenes, Combined V138 improves IDF1 by5.75points and HOTA by5.07points, reducing FN by14.14%relative to the pinned official ByteTrack tracker. However, it increases FP, ID switches and fragmentation and costs approximately4.15times the full-pipeline latency with higher memory. Position estimates improve modestly under common-target/source conditions. The result is a measured quality–cost tradeoff rather than superiority in every metric.”

Label the baseline “official ByteTrack tracker + shared frozen YOLO detections.” The paper's original YOLOX training/test protocol is different. Do not call these scenes an independent test or the same experiment as older Colab timing runs.

## Audit scope

Source hashes, all36 prediction-file hashes, canonical detection-cache hashes, per-trial stream fingerprints, source/vendor configuration, hardware UUIDs, native metric consistency, exported CLEAR TP/IDSW counts, IDF1 arithmetic, timing aggregates, memory peaks and paired position arithmetic were checked locally. The native HOTA implementation was not reexecuted in this audit; its uploaded whole-sequence values are consistent across repeat outputs and the audited frozen source. This is a result-file audit, not a fresh T4 rerun.
