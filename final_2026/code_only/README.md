# Combined V138 — final execution code only

This is the small frozen-model execution package. It contains the final runtime and comparison code, not the historical experiment archive, reports, charts, result ZIPs, dataset images, GT, caches or trained weights. The version-numbered Python filenames are retained because the final code imports them; they are not additional models to select.

## Start here

1. Open `notebooks/V138_vs_Official_ByteTrack_Kaggle_T4.ipynb` in Kaggle to compare Combined V138 with official ByteTrack.
2. Attach the original `V138_T4_Assets.zip` and `V138_T4_Images.zip` as private inputs. These supply the frozen checkpoints, images and GT. This code-only ZIP does not replace those assets.
3. Select a T4 GPU session, enable Internet, and run the notebook from the top. The notebook restricts execution to one visible T4 and verifies input hashes. It includes four paired timing repeats and exports accuracy, position error, runtime and memory results.
4. For the separate unused-classifier experiment, open `notebooks/V138_OSNet_NoClassifier_Kaggle_T4.ipynb` with the same original assets. Its measurements must not be mixed with the official-comparison session.

The notebooks retain the original embedded helper sources and checks. The readable copies are in `experiments/` and `portable_assets/code/`. Module paths and code bytes are unchanged. Asset manifests describe the complete original asset bundle, including external weights/data; they are not a claim that those files are in this ZIP. `CODE_SHA256.json` inventories only this package.

## Where the implementation is

- Own Kalman prediction: `portable_assets/code/kalman.py`.
- IoU/assignment and lifecycle: `assignment.py`, `tracker84.py`, `size_tracker.py`.
- Shared YOLO features and motion MLP: `shared_model.py`, `model82.py`.
- OSNet appearance and memory: `encoder.py`, `vendor_osnet.py`, `features96.py`, `stream125.py`.
- Learned association: `network.py`, `fusion.py`.
- ID candidate/no-match and aliasing: `model95.py`, `features95.py`, `decoder96.py`.
- Continuity/person heads: `model129.py`, `model135.py`, `model137.py`, `features129.py`.
- V138 no-match guard and final inference: `run_colab.py`.
- Bounded history, two-worker preprocessing and CUDA cleanup: `experiments/kaggle_final_comparison_v157/`.
- Whole-sequence metrics, position and resources: evaluation/position/benchmark helpers in that same directory.
- Official ByteTrack and TrackEval vendor code are retained for the comparison and evaluation. Attribution is in `THIRD_PARTY.md` and `third_party_notices/`.

## Training provenance

This package executes the already trained model; it is not a new training release. The original backpropagation scripts and their workspace/cache limitations remain available in the full source archive:
https://github.com/Yamin310702/bytetrack-association-study/tree/main/final_2026/historical_workspace

No thresholds, model weights, numerical precision, ordering or tracking rules were changed when creating this smaller package. Local packaging checks verify source-byte identity and Python/notebook syntax. They do not replace GPU execution or re-measure accuracy.
