# Important development steps

This is a short reading order, rather than a list of every version.

| Stage | What was implemented or investigated | Where to inspect |
|---|---|---|
| 1. Modular tracker | Own NumPy Kalman, IoU, assignment, high/low matching and lifecycle | [Final runtime](portable_assets/code/), especially kalman.py, assignment.py, tracker84.py |
| 2. Shared-feature motion | Selected YOLO layers and Motion MLP trained through backpropagation; visual correction combined with Kalman | [V82 training source](../archive/research_history/historical_workspace/output/research/shared_feature_joint_v82/train82.py), [runtime model](portable_assets/code/model82.py) |
| 3. Learned ID re-linking | Candidate/no-match scoring and ID alias assignment | [V95 training](../archive/research_history/historical_workspace/output/research/learned_relink_v95/train95.py), model95.py and decoder96.py in final runtime |
| 4. Continuity/person separation | Source/rivalry context; frozen-continuity person training; diagnosis of an early source-ID reservation | [V129 training](../archive/research_history/historical_workspace/output/research/conflict_rivalry_relink_v129/train129.py), [V137 training](../archive/research_history/historical_workspace/output/research/frozen_continuity_margin_v137/train137.py) |
| 5. Final V138 and costs | Fixed no-match guard; bounded history, two CPU workers and CUDA cleanup; same-detection official comparison | [run_colab.py](portable_assets/code/run_colab.py), [comparison helpers](experiments/kaggle_final_comparison_v157/), [verified results](verified_results/) |

Training files above are the original historical sources, not a self-contained new training release. They may require original caches and paths. The [public-input notebook](notebooks/V138_Public_Weights_MOT17_Kaggle_T4.ipynb) runs the frozen model. The final system still uses an own Kalman filter; the Motion MLP supplies a selective visual correction rather than replacing every Kalman prediction.

The report records improvements in FN, IDF1 and HOTA together with worse FP, IDSW, Frag and computing costs. Negative results remain in the archive. The final guard is a fixed rule, not a separately trained neural head.
