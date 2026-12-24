# Final Combined V138 materials

[Main review guide](../README.md) · [Important development](DEVELOPMENT.md) · [Archive](../archive/README.md)

| Material | Location |
|---|---|
| Final report | [PDF](report/20233523_YaminMyatAung_CV_Final_Report_STUDENT_FINAL.pdf) and editable Word in report/ |
| Model code | [portable_assets/code/](portable_assets/code/), [module map](SOURCE_MAP.md), [code ZIP](code_only/V138_Final_Code_Only.zip?raw=true) |
| Weights | [Download 38 MiB](weights/V138_Required_Weights.zip?raw=true), [checksums](weights/WEIGHTS_SHA256.json) |
| Run | [Instructions](public_run/README.md), [public MOT17 Kaggle notebook](notebooks/V138_Public_Weights_MOT17_Kaggle_T4.ipynb) |
| Results | [Verified tables and protocols](verified_results/) |
| Implementation/training history | [Five-stage development guide](DEVELOPMENT.md), original sources in archive/ |
| Attribution | [THIRD_PARTY.md](THIRD_PARTY.md), third_party_notices/ |

The final tracker uses its own Kalman filter plus selective learned motion correction, appearance and ID re-linking. In the controlled development comparison FN, IDF1 and HOTA improved, while FP, IDSW, Frag and runtime increased. See the report for values, evaluation conditions and limitations.

The public notebook downloads existing weights; it does not train or tune. Official MOT17 images and GT must be supplied separately. Historical scripts retain original workspace/cache dependencies. The unused-classifier notebook remains a separate measured optimization, not a replacement for the main model or a demonstrated speedup.

Generative AI assisted code development and documentation; attribution to pretrained models, algorithms and evaluation tools remains in the source notices.
