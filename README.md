# Combined V138 — Final Computer Vision Project

가림 이후 같은 사람의 ID를 유지하기 위한 모듈형 추적 시스템입니다. 사전학습 YOLOv8n·OSNet에 자체 Kalman/매칭/생명주기, 공유 특징 Motion MLP와 학습 기반 ID 재연결을 결합했습니다.

## 교수님 검토 순서 / Start here

| 확인할 내용 | 바로가기 |
|---|---|
| **최종 보고서** | [PDF](final_2026/report/20233523_YaminMyatAung_CV_Final_Report_STUDENT_FINAL.pdf) · [편집 가능한 Word](final_2026/report/20233523_YaminMyatAung_CV_Final_Report_STUDENT_FINAL.docx) |
| **최종 모델 코드** | [읽기 가능한 Python 코드](final_2026/portable_assets/code/) · [작은 code-only ZIP](final_2026/code_only/V138_Final_Code_Only.zip?raw=true) · [파일별 설명](final_2026/SOURCE_MAP.md) |
| **필수 가중치** | [23개 checkpoint 다운로드, 38 MiB](https://raw.githubusercontent.com/Yamin310702/bytetrack-association-study/main/final_2026/weights/V138_Required_Weights.zip) · [SHA256](final_2026/weights/WEIGHTS_SHA256.json) |
| **실행 방법** | [쉬운 단계별 안내](final_2026/public_run/README.md) · [Kaggle T4 notebook](final_2026/notebooks/V138_Public_Weights_MOT17_Kaggle_T4.ipynb) |
| **검증된 결과** | [공식 ByteTrack 비교](final_2026/verified_results/official_comparison/) · [전체 표와 검증 기록](final_2026/verified_results/) |
| **중요 개발 과정** | [5단계 개발 요약과 학습 코드](final_2026/DEVELOPMENT.md) · [기존 연구 및 출처](final_2026/THIRD_PARTY.md) |

## 실행 요약

1. [공식 MOT17](https://motchallenge.net/data/MOT17/)에서 training scenes **04-FRCNN, 05-FRCNN, 11-FRCNN**의 이미지·GT·seqinfo.ini를 준비합니다.
2. Kaggle에 데이터를 private input으로 연결하고, 위 public-input notebook을 import합니다.
3. Internet과 T4 세션을 켜고 위에서부터 실행합니다. 코드·가중치는 자동 다운로드되며 hash를 검사합니다. 한 T4만 사용합니다.
4. 결과 ZIP을 Kaggle Output에서 다운로드합니다. 자세한 경로 설정은 실행 안내를 참고하세요.

## 핵심 결과와 한계

동일 YOLO 검출, MOT17 개발 장면 3개, 2,787프레임, 사전 지정 대표 seed 20261203의 비교입니다.

| 지표 | Official ByteTrack | Combined V138 |
|---|---:|---:|
| FN ↓ | 28,557 | 24,519 |
| FP ↓ | 2,579 | 4,299 |
| IDSW ↓ | 127 | 132 |
| Frag ↓ | 299 | 496 |
| IDF1 ↑ | 59.164 | 64.914 |
| HOTA ↑ | 46.999 | 52.066 |
| 전체 처리 시간, ms/frame ↓ | 29.540 | 122.641 |

FN·IDF1·HOTA는 개선되었지만 ID 오류와 비용은 증가했습니다. 개발 장면 결과이며 독립 검증이나 원 논문의 YOLOX benchmark 재현은 아닙니다. 자원 값은 같은 T4 세션의 네 paired repeats 평균입니다. 새 public-input notebook은 설정·hash 검사를 확인했으며 새 전체 T4 run은 아직 수행하지 않았습니다. 기록된 결과는 이전 검증 실행에서 나온 값입니다.

## 이전 기록

오래된 실험·학습 snapshot·발표 전 보고서는 [archive/](archive/README.md)에 모았습니다. 최종 모델을 실행할 때에는 필요하지 않습니다. 원본 기록과 Git 이력은 보존했습니다.
