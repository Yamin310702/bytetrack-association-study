# ByteTrack Association Study

## 최종 프로젝트 보고서와 구현 (2026-12-24)

최종 **Combined V138**의 코드, 학습/분석 소스, 실행 노트북과 검증 결과는 **[final_2026](final_2026/README.md)** 에 정리했습니다.

- [한국어 최종보고서 PDF](final_2026/report/20233523_YaminMyatAung_CV_Final_Report_STUDENT_FINAL.pdf) / [편집 가능한 Word](final_2026/report/20233523_YaminMyatAung_CV_Final_Report_STUDENT_FINAL.docx)
- [모듈 및 학습 코드 안내](final_2026/SOURCE_MAP.md)
- [동일 YOLO 검출의 공식 ByteTrack 비교 노트북](final_2026/notebooks/V138_Public_Weights_MOT17_Kaggle_T4.ipynb)
- [검증된 결과와 프로토콜](final_2026/verified_results/)
- [기존 연구 및 제3자 구성요소 출처](final_2026/THIRD_PARTY.md)

최종 개발 장면 비교에서 FN·IDF1·HOTA는 개선되었지만 FP·IDSW·Frag와 실행 비용은 증가했습니다. 원 논문의 YOLOX benchmark 재현 또는 모든 지표의 우월성을 주장하지 않습니다. 필요한 가중치는 아래 링크에서 제공하며, 영상과 GT는 공식 MOT17 데이터에서 준비합니다. 교수 제공 HWP와 예시의 구조에 맞춘 16쪽 보고서를 제공합니다. 레거시 글꼴은 설치된 Hancom 글꼴로 대체하였으며, 자세한 적용 범위는 report/TEMPLATE_ADAPTATION_NOTES.md에 기록했습니다. eClass 제출은 별도입니다.

## Easy run and required downloads

1. [Download the required frozen weights (38 MiB)](https://raw.githubusercontent.com/Yamin310702/bytetrack-association-study/main/final_2026/weights/V138_Required_Weights.zip).
2. Obtain images and GT from the [official MOT17 dataset page](https://motchallenge.net/data/MOT17/): training scenes **MOT17-04-FRCNN, MOT17-05-FRCNN, MOT17-11-FRCNN**.
3. Import the [public-input Kaggle notebook](final_2026/notebooks/V138_Public_Weights_MOT17_Kaggle_T4.ipynb), attach MOT17 as a private input, enable Internet and a T4 session, then run top to bottom. The notebook downloads the code/weights automatically, verifies hashes, and exports the results ZIP.

[Detailed step-by-step instructions](final_2026/public_run/README.md) · [Code-only ZIP](final_2026/code_only/V138_Final_Code_Only.zip?raw=true) · [Weight checksums](final_2026/weights/WEIGHTS_SHA256.json).

Only the required 23 checkpoint files are included. No MOT17 images/GT are published in this repository. The new notebook does not require the former private V138 asset ZIPs. Older notebooks retain their original inputs; use the public-input notebook above for these downloads. A new T4 execution is required to obtain new accuracy/runtime measurements.

## 초기 ByteTrack 통제 실험

아래 내용은 최종 V138과 구분되는 초기 YOLOX 기반 재현·분석 기록입니다.

공식 YOLOX + ByteTrack 구현을 이용한 **저신뢰도 2차 연관 단계의 통제 비교**입니다. 컴퓨터비전 수업의 재현·분석 프로젝트이며 새로운 추적 알고리즘을 제안한 결과는 아닙니다.

English: Reproduction and controlled ablation of ByteTrack's low-confidence association, using identical cached YOLOX detections.

## 연구 질문

동일한 검출 결과와 추적 설정에서 저신뢰도 2차 연관을 사용하면, 보행자의 ID 유지와 미검출·오탐지에 어떤 변화가 나타나는가?

## 완료한 실험

- 원 저자들의 YOLOX-X ablation 체크포인트와 BYTETracker 실행.
- MOT17의 고유 장면 7개, 문서화한 half-validation 구간 **2,652 프레임** 평가.
- Full ByteTrack과 high-confidence-only 변형에 **같은 검출 캐시** 입력.
- High-only는 저신뢰도 후보 마스크만 비우고 다른 설정은 유지.
- 문서화한 추론 래퍼와 TrackEval을 통한 평가.

High-only는 **SORT 전체 구현이 아닌 ByteTrack ablation**입니다. 데이터셋의 FRCNN 접미사는 장면 복제본 이름이며, 본 실험의 검출기는 YOLOX입니다.

## 전체 결과

| 지표 | High-only | Full ByteTrack | Full − High-only |
|---|---:|---:|---:|
| MOTA | 76.83 | 77.93 | +1.09 pp |
| IDF1 | 77.59 | 79.97 | +2.38 pp |
| HOTA | 66.46 | 67.94 | +1.49 pp |
| ID switches | 196 | 173 | −23 |
| False positives | 1,697 | 2,633 | +936 |
| False negatives | 10,591 | 9,090 | −1,501 |

차이는 반올림 전 수치로 계산합니다. 원본 수치와 장면별 결과는 [comparison.csv](results/comparison.csv), 변화량은 [full_minus_high_only.csv](results/full_minus_high_only.csv)에 있습니다.

전체 추적 성능과 미검출은 개선되지만 오탐지는 증가했습니다. 모든 장면에서 같은 이득을 얻지는 않았습니다. 이 표는 본 프로젝트의 측정값이며 원 논문의 표를 옮긴 값이 아닙니다.

## Colab 실행 순서

각 노트북을 Google Colab의 **File → Upload notebook**으로 열고 위에서부터 실행하세요. 노트북의 설치·체크포인트·데이터 준비 셀을 포함해 실행합니다.

| 순서 | 노트북 | 목적 | 환경 |
|---|---|---|---|
| 1 | [First Run](notebooks/ByteTrack_Official_First_Run_Colab.ipynb) | 공식 코드의 짧은 영상 실행 확인 | GPU |
| 2 | [MOT17 Half-validation](notebooks/ByteTrack_Official_MOT17_HalfVal_Colab.ipynb) | baseline 평가. 전체 평가 시 ALL_SEQUENCES=True | GPU |
| 3 | [Controlled Comparison](notebooks/ByteTrack_Official_Controlled_Comparison_Colab.ipynb) | 동일 검출 캐시로 Full/High-only 비교 | GPU |
| 4 | [Visual Examples](notebooks/ByteTrack_Visual_Examples_Colab.ipynb) | 저장한 결과를 영상으로 검토 | CPU |
| 5 | [Identity Change](notebooks/ByteTrack_Identity_Change_Example_Colab.ipynb) | G32의 ID 연속성 사례 검토 | CPU |

Colab 바로 열기: [Baseline 평가](https://colab.research.google.com/github/Yamin310702/bytetrack-association-study/blob/main/notebooks/ByteTrack_Official_MOT17_HalfVal_Colab.ipynb) · [통제 비교](https://colab.research.google.com/github/Yamin310702/bytetrack-association-study/blob/main/notebooks/ByteTrack_Official_Controlled_Comparison_Colab.ipynb)

처음 세 단계는 pretrained detector를 사용하며 새 학습은 필요하지 않습니다. 공식 MOT17 이미지 ZIP은 약 5.5 GB입니다. 결과 ZIP은 각 단계에서 내려받아 보관하며, 시각화 단계에는 3단계의 결과 ZIP이 필요합니다. GPU 제공 여부와 실행 시간은 Colab 세션에 따라 달라집니다.

## 재현 및 해석 자료

- [실험 조건과 재현 절차](docs/reproducibility.md)
- [시각 사례와 해석 한계](docs/visual_examples.md): [회복 영상](assets/recovery/comparison.mp4) · [ID 변화 영상](assets/identity_change/comparison.mp4)
- [향후 개선 계획](docs/future_work.md)
- [결과 파일의 출처](results/PROVENANCE.md)
- [원 코드와 제3자 자료의 출처](ACKNOWLEDGMENTS.md)

선택한 비교 영상 2개와 키프레임 4개를 `assets/`에 제공합니다. 전체 원 데이터, 정답 주석 파일, 모델 가중치, 전체 원본 영상, 전체 결과 ZIP은 포함하지 않습니다.


## 참고자료

- Yifu Zhang et al. *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*. ECCV 2022. [Paper](https://arxiv.org/abs/2110.06864), [official code](https://github.com/FoundationVision/ByteTrack).
- [MOT17 dataset](https://motchallenge.net/data/MOT17/).
- [TrackEval evaluator](https://github.com/JonathonLuiten/TrackEval).

