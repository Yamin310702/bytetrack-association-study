# Combined V138 final project materials

컴퓨터비전프로젝트 최종 보고서의 구현 코드와 재현 자료입니다. 새 검출기를 처음부터 개발한 프로젝트가 아니라, 사전학습 검출기와 자체 추적 모듈, 학습된 motion/ID re-linking head를 구성하고 성능과 실패 원인을 분석한 프로젝트입니다.

## Main results

Official ByteTrack tracker with identical frozen YOLO detections versus Combined V138, MOT17-04/05/11 full development sequences:

- Primary IDF1 59.164 → 64.914, HOTA46.999 → 52.066; FN28,557 → 24,519.
- FP2,579 → 4,299; IDSW127 → 132; Frag299 → 496.
- Same-session T4 full pipeline29.540 → 122.641ms/frame. No claim of overall superiority or paper benchmark reproduction.
- Separate same-session classifier-removal ablation: allocated275.446 → 268.779MiB, reserved354 → 338MiB, runtime123.274 → 123.141ms/frame, sampled RSS1742.70 → 1761.79MiB. Exact outputs/accuracy retained; no demonstrated speedup.

Do not mix resource values from the two sessions. All three seeds are reported; primary seed20261203 was predeclared. The detector/motion checkpoint is shared across the downstream seed variants, not three independent full-detector trainings.

## Reproduce frozen comparisons

Start with the [public weights + official MOT17 instructions](public_run/README.md). The [new Kaggle notebook](notebooks/V138_Public_Weights_MOT17_Kaggle_T4.ipynb) downloads code and weights automatically; attach official MOT17 training data as a private input. The previous private asset ZIPs are not needed for this new notebook. Older notebooks retain their original-bundle setup.

- [Required weights download](https://raw.githubusercontent.com/Yamin310702/bytetrack-association-study/main/final_2026/weights/V138_Required_Weights.zip) — 23 original files, 38 MiB, all three seeds/scenes.
- [Official MOT17 dataset](https://motchallenge.net/data/MOT17/) — use training scenes 04/05/11-FRCNN with images, GT and seqinfo.ini.
- [Code-only download](code_only/V138_Final_Code_Only.zip?raw=true).

Checkpoints and required input files are hash-verified. Dataset imagery and GT are not redistributed here. Model weights are inference dependencies; historical training caches are still outside this portable execution workflow.

## Code and attribution

See `SOURCE_MAP.md` for implemented modules, training scripts and historical-source limitations. `verified_results/` contains audited tables, protocols and hash-check records. Upstream ByteTrack, YOLO/Ultralytics, OSNet/deep-person-reid, MOTChallenge and TrackEval are credited in `THIRD_PARTY.md`. This is not an official implementation from those authors.

Generative AI assisted code development, documentation and checking. The project distinguishes own module assembly/learning/evaluation work from pretrained models and upstream implementations, and reports limitations and unfavorable experiments. Numerical results come from saved experiment files, not generated examples.

## Final report

The preferred course-format Korean report and editable Word file are `report/20233523_YaminMyatAung_CV_Final_Report_STUDENT_FINAL.pdf` and `.docx`. They follow the supplied template/example structure, with documented legacy-font substitutions and full-width technical exhibits. The earlier `_REVIEW` draft is retained as an archive. See the report submission note and `TEMPLATE_ADAPTATION_NOTES.md`.

## Small code-only download

[Download the final execution code ZIP](code_only/V138_Final_Code_Only.zip). Contains the final model runtime, comparison/evaluation helpers and two Kaggle notebooks. Historical experiments, reports, results and external model/data assets are excluded. The full training-source archive remains available separately.
