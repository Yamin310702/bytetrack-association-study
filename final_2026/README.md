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

Import a notebook from `notebooks/` into Kaggle; attach the original private V138_T4_Assets and Images datasets; select T4 ×2 and Internet ON; run from the top. Only one visible T4 is used. The notebook verifies all original assets, source hashes, exact detections/embeddings/outputs, native whole-sequence accuracy and four balanced paired repeats, then exports a results ZIP.

**Artifact dependency:** Original trained weights and MOT17 images/GT are not included in this GitHub source addition. Reproduction requires the original `V138_T4_Assets.zip` and `V138_T4_Images.zip` or an equivalent hash-verified copy. Their checksums and model paths are in `portable_assets/FILES_SHA256.json` and `manifest.json`. This release does not claim all training data/caches have been independently reconstructed from scratch. Obtain MOT17 from its publisher. Large original artifacts must be shared separately if a reviewer needs to execute the frozen checkpoints.

## Code and attribution

See `SOURCE_MAP.md` for implemented modules, training scripts and historical-source limitations. `verified_results/` contains audited tables, protocols and hash-check records. Upstream ByteTrack, YOLO/Ultralytics, OSNet/deep-person-reid, MOTChallenge and TrackEval are credited in `THIRD_PARTY.md`. This is not an official implementation from those authors.

Generative AI assisted code development, documentation and checking. The project distinguishes own module assembly/learning/evaluation work from pretrained models and upstream implementations, and reports limitations and unfavorable experiments. Numerical results come from saved experiment files, not generated examples.

## Final report

The preferred course-format Korean report and editable Word file are `report/20233523_YaminMyatAung_CV_Final_Report_STUDENT_FINAL.pdf` and `.docx`. They follow the supplied template/example structure, with documented legacy-font substitutions and full-width technical exhibits. The earlier `_REVIEW` draft is retained as an archive. See the report submission note and `TEMPLATE_ADAPTATION_NOTES.md`.

## Small code-only download

[Download the final execution code ZIP](code_only/V138_Final_Code_Only.zip). Contains the final model runtime, comparison/evaluation helpers and two Kaggle notebooks. Historical experiments, reports, results and external model/data assets are excluded. The full training-source archive remains available separately.
