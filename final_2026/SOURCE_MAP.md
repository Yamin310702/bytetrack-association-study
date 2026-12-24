# Final implementation map

## Runtime code

- `portable_assets/code/kalman.py`: own constant-velocity filter and uncertainty updates.
- `portable_assets/code/assignment.py`: own IoU and assignment implementation.
- `portable_assets/code/tracker84.py`: confirmed/high/low/recovery/tentative/lifecycle stages.
- `portable_assets/code/shared_model.py`, `model82.py`: shared YOLO P3 motion model.
- `portable_assets/code/encoder.py`, `vendor_osnet.py`: frozen OSNet x0.25 extraction; upstream attribution retained.
- `portable_assets/code/fusion.py`: learned motion/appearance association residual on frozen base ranker.
- `portable_assets/code/model95.py`, `features95.py`, `decoder96.py`: candidate/no-match re-linking and global alias assignment.
- `portable_assets/code/model129.py`, `features129.py`, `model135.py`, `model137.py`: continuity/source/rivalry/person heads.
- `portable_assets/code/run_colab.py`: portable Combined forward, including the V138 no-match-preserving guard.
- `experiments/kaggle_osnet_classifier_v159/classifier_variant.py`: remove only unused eval classifier.

## Backpropagation training and negative results

Original training source is preserved under [`archive/research_history/historical_workspace/output/research/`](../archive/research_history/historical_workspace/output/research/). See the [short development guide](DEVELOPMENT.md).

- `shared_feature_joint_v82/train82.py`: AdamW, joint detector/motion gradients, fixed epoch2, layer-gradient audit.
- `learned_relink_v95/train95.py`, `model95.py`: candidate/no-match losses and source-scene folds.
- `conflict_rivalry_relink_v129/train129.py`: source/rivalry/continuity supervision and protected prior matches.
- `frozen_continuity_margin_v137/train137.py`: fixed60-update person training, frozen continuity, matched refit/protection comparison.
- `person_nomatch_guard_v138/adapter138.py`: fixed GT-free runtime guard; no extra guard training.
- V139/V140 and other experiments remain in the source archive; they are not silently selected as final models.

Historical scripts reflect the original workspace and may reference old caches or local paths. They are not claimed to be a self-contained one-click training release. Use the portable notebooks for the frozen comparison, and the archive to inspect original training/evaluation logic.
