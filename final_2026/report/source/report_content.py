"""Korean final-report narrative; numbered citations follow the professor's format."""
from pathlib import Path
import csv,json
HERE=Path(__file__).resolve().parent
GITHUB='https://github.com/Yamin310702/bytetrack-association-study'
TITLE='학습 기반 ID 재연결을 결합한 모듈형 다중 객체 추적기의 구현과 분석'
SUBTITLE='동일 검출 조건의 ByteTrack 비교와 출력 보존 GPU 메모리 최적화'
ABSTRACT=(
 '본 프로젝트는 사람이 가려졌다가 다시 나타날 때 이전 ID를 유지하는 문제를 다룬다. 사전학습 YOLOv8n과 OSNet을 사용하고, Kalman 예측, IoU 계산, 할당, 트랙 생명주기 및 학습 기반 ID 재연결 모듈을 구성하였다. YOLO 내부 특징을 이용하는 Motion MLP와 candidate/no-match 및 person·continuity head를 역전파로 학습한 뒤, 학습된 점수와 고정된 안전 규칙을 결합하였다.',
 '최종 비교에서는 공식 ByteTrack 추적기와 Combined V138에 정확히 같은 YOLO 검출을 입력하였다. 이미 개발에 사용한 MOT17의 04·05·11 장면 전체 2,787프레임에서 대표 seed의 IDF1은 59.164에서 64.914로, HOTA는 46.999에서 52.066으로 높아졌고 FN은 28,557에서 24,519로 줄었다. 반면 FP, ID switch, fragmentation은 증가했으며 전체 파이프라인은 약 4.15배 느렸다. 따라서 모든 지표에서 우수한 모델이라고 결론 내리지 않았다.',
 '별도 T4 세션에서는 OSNet이 평가 모드에서 사용하지 않는 classifier만 제거하였다. 세 seed의 출력과 정확도는 그대로였고 네 쌍의 반복 모두에서 peak allocated GPU memory가 6.67 MiB, reserved memory가 16 MiB 줄었다. 실행 시간은 실질적으로 같았고 CPU RAM은 조금 증가하였다. 본 결과의 핵심은 새 검출기를 제안하는 것이 아니라, 추적 모듈을 구현·학습하고 정확도, 실패 사례 및 자원 비용을 같은 조건에서 확인한 데 있다.'
)

REFERENCES=[
 ('[1] Y. Zhang, P. Sun, Y. Jiang, D. Yu, F. Weng, Z. Yuan, P. Luo, W. Liu, and X. Wang, “ByteTrack: Multi-Object Tracking by Associating Every Detection Box,” European Conference on Computer Vision (ECCV), 2022.', 'https://arxiv.org/abs/2110.06864'),
 ('[2] A. Bewley, Z. Ge, L. Ott, F. Ramos, and B. Upcroft, “Simple Online and Realtime Tracking,” IEEE International Conference on Image Processing (ICIP), 2016.', 'https://arxiv.org/abs/1602.00763'),
 ('[3] N. Wojke, A. Bewley, and D. Paulus, “Simple Online and Realtime Tracking with a Deep Association Metric,” IEEE International Conference on Image Processing (ICIP), 2017.', 'https://arxiv.org/abs/1703.07402'),
 ('[4] Ultralytics, “YOLOv8 Documentation” and ultralytics software. 본 실험의 설치 버전: 8.4.220. 접속일: 2026-12-24.', 'https://docs.ultralytics.com/models/yolov8/'),
 ('[5] K. Zhou, Y. Yang, A. Cavallaro, and T. Xiang, “Omni-Scale Feature Learning for Person Re-Identification,” IEEE/CVF International Conference on Computer Vision (ICCV), 2019.', 'https://openaccess.thecvf.com/content_ICCV_2019/html/Zhou_Omni-Scale_Feature_Learning_for_Person_Re-Identification_ICCV_2019_paper.html'),
 ('[6] FoundationVision, “ByteTrack” official source repository. 비교 소스 고정 commit: d1bf0191adff59bc8fcfeaa0b33d3d1642552a99. 접속일: 2026-12-24.', 'https://github.com/FoundationVision/ByteTrack'),
 ('[7] K. Zhou et al., “deep-person-reid” software repository. OSNet x0.25 및 MSMT17 사전학습 특징 추출기를 사용. 접속일: 2026-12-24.', 'https://github.com/KaiyangZhou/deep-person-reid'),
 ('[8] J. Luiten, A. Osep, P. Dendorfer, P. Torr, A. Geiger, L. Leal-Taixé, and B. Leibe, “HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking,” International Journal of Computer Vision, vol. 129, pp. 548–578, 2021.', 'https://arxiv.org/abs/2009.07736'),
 ('[9] J. Luiten et al., “TrackEval” evaluation software repository. HOTA, CLEAR 및 Identity 평가 구현을 참조. 접속일: 2026-12-24.', 'https://github.com/JonathonLuiten/TrackEval'),
 ('[10] P. Dendorfer et al., “MOTChallenge: A Benchmark for Single-Camera Multiple Target Tracking,” International Journal of Computer Vision, 2021.', 'https://doi.org/10.1007/s11263-020-01393-0'),
 ('[11] MOTChallenge, “MOT17 Dataset.” 접속일: 2026-12-24.', 'https://motchallenge.net/data/MOT17/'),
 ('[12] PyTorch Contributors, “Numerical Accuracy” and “CUDA Semantics,” PyTorch Documentation. 접속일: 2026-12-24.', 'https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html'),
 ('[13] Yamin Myat Aung, “ByteTrack Association Study,” 프로젝트 소스 저장소. 본 보고서의 최종 코드 및 실험 자료는 final_2026 추가 패키지로 구성. 2026.', GITHUB),
]

def p(s):return ('p',s)
def h(s):return ('sub',s)
def eq(s):return ('eq',s)
def tab(caption,heads,rows):return ('table',dict(caption=caption,headers=heads,rows=rows))
def fig(name,caption):return ('fig',dict(name=name,caption=caption))

SECTIONS=[
('1. 연구 배경과 목표',[
 p('다중 객체 추적은 프레임마다 사람을 검출하는 일과, 서로 다른 프레임의 검출이 같은 사람인지 연결하는 일을 함께 수행한다. ByteTrack은 높은 점수의 검출을 먼저 연결하고, 남은 트랙에 낮은 점수의 검출을 다시 활용하는 방식으로 이 문제에 접근한다[1]. 본 프로젝트는 이 원리를 이해하고 직접 구성한 추적기의 각 모듈이 실제 출력에 어떤 영향을 주는지 확인하는 것을 출발점으로 삼았다.'),
 p('수업 피드백에서는 기존 코드를 실행하는 데 그치지 않고 모듈을 구현하여 검증할 것, 낮은 점수 박스의 이득과 오탐지 증가를 함께 살필 것, 그리고 위치 예측과 사람의 정체성 연결을 구분할 것을 요구하였다. 이후에는 YOLO의 내부 특징과 역전파 학습을 추적에 활용하고, 최종적으로 GT 위치 오차 및 시간·공간 비용을 공식 추적기와 비교하는 방향으로 진행하였다.'),
 p('이를 세 가지 질문으로 정리하였다. 첫째, 관측이 끊긴 사람에게 motion과 appearance를 함께 쓰면 ID 연결이 좋아지는가? 둘째, 학습된 점수가 높아져도 잘못된 이전 ID를 가져가는 문제를 어떻게 확인할 수 있는가? 셋째, 정확도를 유지하는 구현 최적화로 자원 비용을 줄일 수 있는가?'),
 tab('표 1. 프로젝트에서 구성한 부분과 기존 연구를 사용한 부분',['구분','사용·구현 내용'],[
  ['사전학습 모듈 사용','YOLOv8n 검출기[4], OSNet 외형 특징 추출기[5,7]'],
  ['직접 구성한 추적 모듈','NumPy Kalman filter, IoU, Hungarian 기반 할당, 단계별 matching, confirm/lost/삭제 규칙'],
  ['역전파 학습 모듈','공유 P3 Motion MLP, motion–appearance score 보정, candidate/no-match, continuity/source/person head'],
  ['고정 추론 규칙','V138 no-match 보존 guard, alias 충돌 방지, 후보 eligibility와 생명주기'],
  ['검증·분석','공식 ByteTrack 동일 검출 비교[6], native TrackEval[9], GT 위치 오차, T4 자원 측정, 실패 개입 실험']]),
 p('새 검출기 또는 새로운 ReID backbone을 처음부터 제안한 것은 아니다. 또한 Combined V138은 프로젝트 내부 버전명이며, 문헌에 발표된 별도 알고리즘의 이름이 아니다. 본인의 구현 범위와 기존 연구의 기여를 구분하여 설명한다[13].')]),
('2. 관련 연구와 비교 기준',[
 p('SORT는 Kalman filter와 Hungarian 할당을 결합한 간단한 tracking-by-detection 구조를 제시한다[2]. Deep SORT는 여기에 학습된 appearance 정보를 더해 연결을 보조한다[3]. 본 프로젝트의 모듈형 구성은 이러한 역할 분리를 참고하지만, 자체 Kalman 상태와 출력 규칙을 사용하므로 SORT 또는 Deep SORT 전체를 그대로 재현한 모델이라고 부르지 않는다.'),
 p('ByteTrack의 중심 아이디어는 높은 점수의 검출과 연결되지 않은 트랙에 낮은 점수의 검출을 추가로 사용하는 것이다[1]. 공식 비교에는 공개된 ByteTrack 추적 소스를 특정 commit으로 고정하였다[6]. 그러나 검출기는 원 논문의 YOLOX 조건 대신 본 프로젝트의 동일한 YOLO 검출을 공유하였다. 따라서 아래 결과는 공식 추적기의 통제 비교이며 원 논문 benchmark 수치의 재현은 아니다.'),
 p('YOLOv8n은 Ultralytics에서 제공하는 검출 모델을 사용하였다[4]. OSNet은 사람의 외형을 구분하기 위한 다중 스케일 특징 표현을 학습하는 ReID 모델이다[5]. 본 프로젝트에서는 공개 MSMT17 사전학습 OSNet x0.25를 동결하여 512차원 특징을 얻었다[7]. 현재 사람 사진 자체를 장기 저장하는 별도 시스템이 아니라, 트랙별 특징 벡터와 제한된 관측 이력을 유지하는 방식이다.'),
 p('HOTA는 검출과 연관 품질을 함께 살피는 평가 지표이며, 단순 ID switch 개수와 다른 측면을 반영한다[8]. 본 프로젝트는 TrackEval의 HOTA, CLEAR 및 Identity 구현을 사용하여 전체 시퀀스 단위로 평가하고[9], FN·FP·IDSW·Frag·IDF1을 함께 제시한다. 프레임 조각의 IDF1/HOTA를 단순 평균하여 전체 수치로 사용하지 않았다.'),
 p('데이터는 MOTChallenge의 MOT17 장면을 사용하였다[10,11]. 파일명의 FRCNN 접미사는 원 데이터 장면의 식별명이며, 본 실험에서 FRCNN 검출기를 실행했다는 뜻은 아니다. 최종 수치의 검출 입력은 공유된 YOLO 결과이다.')]),
('3. 전체 구조와 정보 흐름',[
 fig('architecture.png','그림 1. Combined V138의 추론 경로. 실선은 추론 데이터 흐름이며 GT는 추론 입력에 포함되지 않는다. 그림은 본 프로젝트의 구현을 바탕으로 직접 구성하였다.'),
 p('현재 프레임은 YOLO를 통과하여 박스와 신뢰도 점수, stride-8 P3 특징을 만든다. 각 사람 crop은 동결된 OSNet을 통과하여 외형 벡터가 된다. 기존 트랙의 Kalman 예측과 외형 메모리를 이용해 단계별 후보를 연결하고, 새 트랙이 확인되는 시점에는 이전 ID와 재연결할 후보를 별도로 구성한다.'),
 p('동작을 두 층으로 나누었다. 기본 tracking 층은 위치 예측, 점수별 matching, 확인과 소실 처리를 담당한다. 후단 re-linking 층은 확인된 새 트랙의 출력 ID를 과거 ID와 연결할지 판단한다. 후단은 박스 위치나 검출 점수를 새로 생성하지 않으며, alias를 통해 출력 ID를 매핑한다.'),
 p('검출기와 Motion MLP는 과거 학습 단계에서 함께 업데이트되었지만, 최종 비교에서는 모든 신경망을 eval 모드로 고정하였다. 추론 때 가중치가 변하지 않는다는 의미의 frozen과, 학습 때 한 번도 역전파하지 않았다는 의미는 구분해야 한다. 후자는 본 모델에 해당하지 않는다.')]),
('4. 기본 추적 모듈의 구현',[
 h('4.1. Kalman 예측과 보정'),
 p('자체 filter의 상태는 중심, 크기, 속도를 포함하는 x=[cx,cy,w,h,vx,vy,vw,vh]이고 관측은 z=[cx,cy,w,h]이다. 다음 프레임에서 중심과 크기가 일정 속도로 변한다고 가정한다. 공식 ByteTrack의 xyah 상태와 다르므로 두 filter의 출력이 비트 단위로 같아야 한다고 가정하지 않았다.'),
 eq('x⁻ = F x,    P⁻ = F P Fᵀ + Q'),
 eq('S = H P⁻ Hᵀ + R,    K = P⁻ Hᵀ S⁻¹,    x = x⁻ + K(z − Hx⁻)'),
 p('코드에서는 역행렬을 직접 만들지 않고 선형방정식을 풀어 K를 구한다. 공분산은 Joseph 형태로 업데이트하고 대칭화한다. Q와 R은 현재 높이에 비례하여 정해지며, 관측이 없는 동안에는 predict만 수행한다. 즉, detection을 버렸다고 사람의 관측값을 임의로 생성하지 않는다. 대응 코드는 kalman.py의 predict와 update이다.'),
 h('4.2. 후보 matching과 트랙 생명주기'),
 eq('IoU(A,B) = area(A∩B) / area(A∪B)'),
 p('검출 신뢰도 0.60 이상은 high, 0.10 이상 0.60 미만은 low로 나눈다. 기본 high 후보의 IoU 기준은 0.30, low/recovery는 0.50이다. 이 값은 자체 tracker84.py 설정이며, 공식 ByteTrack의 cost 기준과 동일한 숫자 의미로 비교해서는 안 된다.'),
 tab('표 2. 최종 자체 추적기의 처리 순서',['순서','규칙'],[
 ['High matching','확인된 기존 트랙과 high 검출을 먼저 연결한다.'],
 ['Low matching','직전 프레임에서 관측된 미연결 confirmed 트랙에 low 검출을 연결한다.'],
 ['Short-gap recovery','이전 관측 이후 missing frame이 1–4인 retained confirmed 트랙에 남은 low 박스를 연결한다.'],
 ['Tentative confirmation','남은 high 박스로 이전 프레임 tentative 트랙을 확인한다. 실패한 tentative 트랙은 유지하지 않는다.'],
 ['Birth / lost / expiry','남은 high 박스로 새 트랙을 만든다. 첫 프레임은 바로 출력하고, 이후 새 트랙은 확인을 기다린다. confirmed 미연결 트랙은 lost로 두며 FPS에 따른 보존 한도를 적용한다.']]),
 p('Low 박스만으로 새 트랙을 만들지 않는다. 출력된 자체 박스는 관측 검출 박스인 반면 공식 ByteTrack은 Kalman 보정 박스를 출력한다. 확인, matching pool, 회복과 출력 geometry가 다르기 때문에 동일 검출을 입력해도 TP·FN·FP가 달라질 수 있다. 이번 전체 비교만으로 각 차이의 기여도를 모두 분리하지는 못했다.')]),
('5. YOLO 공유 특징과 Motion MLP 학습',[
 fig('motion_training.png','그림 2. V82 공유 특징 motion head와 학습 신호. 점선 역방향 화살표는 학습 때만 사용된다. NMS, Hungarian, Kalman 및 최종 tracking metric을 통과하는 end-to-end 미분은 하지 않는다.'),
 p('이전 박스의 중심을 기준으로 폭·높이를 두 배로 확장한 영역을 만들고, 이전 및 현재 P3에서 각각 3×3 위치를 bilinear sampling한다. 각 영역의 평균은 64차원이며 정규화한 old, new, new−old를 합치면 192차원이다. 이전 중심·크기와 시간 간격 5차원을 더하여 197차원 입력을 만든다. 이 연산은 explicit grid_sample이며 torchvision ROIAlign과 동일하다고 주장하지 않는다.'),
 eq('u = [normalize(old), normalize(new), normalize(new)−normalize(old), cx,cy,w,h,Δt]'),
 eq('d = 2 tanh(MLP₁₉₇→₆₄→₃₂→₂(u)),    L = Ldet + SmoothL1(d, dGT)'),
 p('숨은 층에는 ReLU를 사용하며 displacement는 이전 박스 폭·높이 단위이다. 여기서 dGT는 loss를 계산하기 위한 정답이며 forward 입력으로 현재 GT 박스를 주지 않는다. 학습에는 GT 이전 박스를 사용하지만 실제 추론에는 과거 트랙 박스를 사용하므로 teacher-forcing과 추론 입력 차이는 한계로 남는다.'),
 p('V82에서는 동일 초기 상태에서 frozen-motion과 joint-motion을 각각 2 epoch, 96 update 학습하였다. AdamW의 motion learning rate는 0.001, 선택 YOLO 층은 0.00001, weight decay는 0.0001이다. joint arm의 YOLO layer index는 9,15,18,21,22이며 BatchNorm 통계와 DFL 적분 가중치는 고정하였다. 최종 epoch2를 미리 정해 사용하였다.'),
 p('저장된 gradient audit에서 motion-only loss는 YOLO 층 9와 15까지 역전파되었고, 이 probe에서 18·21·22는 0이었다. detection+motion 전체 loss에서는 선택 층 모두에서 gradient를 확인했으며 YOLO state tensor 90개가 바뀌었다. 따라서 “모든 YOLO 층이 motion loss로 학습되었다”라고 쓰지 않았다. frozen arm에서는 YOLO 변경이 0개였다.'),
 eq('cused = 0.75 cKalman + 0.25 cvisual'),
 p('최종 추론의 보정은 retained lost 트랙 중 missing gap 1–4에 한정한다. 수정하는 값은 matching에 쓸 예측 중심이며, Kalman state와 covariance 자체, 크기 및 출력 박스를 직접 덮어쓰지 않는다. 현재 이미지의 P3를 보기 때문에 이 예측은 미래 영상을 보지 않는 blind forecasting과 다르다.')]),
('6. 외형 메모리와 학습 기반 ID 재연결',[
 h('6.1. 기본 matching의 motion-appearance score 보정'),
 p('기본 matching 단계에는 pair 18차원과 query 9차원을 받는 기존 ranker 위에 motion, appearance, gate 및 query 보정 head를 더한 residual score를 사용한다. motion은 11→16→1, appearance는 6→16→1, gate는 context 8→8→1, query 보정은 9→16→1이며 숨은 층은 ReLU이다. gate의 sigmoid 출력 α는 후보의 문맥에 따라 motion과 appearance residual을 결합한다. 최종 checkpoint의 adaptive 설정은 True이며 seed20261201 checkpoint를 공통으로 동결하여 사용하였다.'),
 eq('sassoc = sbase + α m(pmotion) + (1−α) a(pappearance) − r(q),    α = σ(g(pcontext))'),
 p('이 식은 앞 절의 0.75 Kalman + 0.25 visual 위치 보정과 다른 역할이다. 앞 절은 matching 전에 예측 중심을 바꾸고, 여기서는 이미 gate 안에 들어온 후보의 연결 점수를 바꾼다. 최종 tracker의 gate_mode는 baseline이므로 Mahalanobis 또는 새로운 gate 확대를 최종 모델에 포함한 것으로 설명하지 않았다.'),
 h('6.2. 외형 메모리와 candidate/no-match 입력'),
 p('OSNet의 512차원 벡터를 L2 정규화하고 트랙별 EMA와 최근 high 관측을 저장한다[5,7]. EMA는 이전 값 0.9와 새 값 0.1을 합친 후 다시 정규화한다. 최적화된 구현에서는 필요한 최근 high 관측 2개, source context 이력 12개 등을 제한하여 유지한다. alias 기록 등 모든 상태가 상수 공간이라는 뜻은 아니다.'),
 p('재연결 후보에는 같은 사람으로 보이는 정도, 위치 겹침, 예측과 검출 중심의 상대 거리, 크기 비율, gap, 점수, 이전 ID 사용 여부 및 메모리 준비 상태 등을 넣는다. 후보 pair는 26차원, query 요약은 12차원이다. candidate head는 26→16(ReLU)→1, no-match head는 12→8(ReLU)→1이며 출력은 확률이 아니라 logit이다.'),
 eq('Aij = candidate_logit(i,j) − no_match_logit(i) − bias'),
 p('bias는 seed 20261201/2/3에 대해 각각 1/0/2로 이미 고정되어 있다. 점수가 양수라도 occupied source, 시간 중복, 이미 사용된 alias 등의 eligibility를 만족해야 한다. 여러 query가 같은 이전 ID를 요구하면 개별 argmax를 무조건 적용하지 않고, no-match를 허용하는 전역 할당으로 충돌을 처리한다.'),
 h('6.3. 정체성과 이전 ID 연속성의 분리'),
 p('같은 사람으로 보인다는 사실과 그 사람에게 그 이전 ID를 주어도 된다는 판단은 다르다. 이를 분리하기 위해 pair 26, query 12, source history 18, rivalry 8을 합친 64차원 context를 만들었다. source는 18→16→8, continuity risk는 context64+source8의 72→24→1, person head는 64→16→1 구조이다. continuity/source 부분은 2,226개, 추가 person head는 1,057개 파라미터이다.'),
 eq('sprior = sbase − 4σ(zcontinuity),    sfused = sbase − 4σ(zcontinuity − tanh(zperson))'),
 p('V138은 A0=sprior−no_match−bias≤0인 경우 sguard=min(sfused,sprior)를 적용하고, 그 외에는 sfused를 사용한다. 즉, 기존에 거절한 연결을 person 보정만으로 새로 허용하지 못하게 한다. 이 guard는 학습된 점수를 사용하는 고정 규칙이며 별도로 역전파한 head가 아니다. 기존에 양수였던 잘못된 후보까지 모두 차단하는 보장은 없다.')]),
('7. 학습 조건과 모듈 검증',[
 tab('표 3. 최종 구성으로 이어진 학습 단계와 검증 범위',['단계','학습 내용','설정·주의점'],[
 ['Shared motion V82','YOLO 선택 층과 Motion MLP','2 epoch, AdamW, motion lr0.001 / YOLO lr0.00001, loss=Ldet+Lmotion'],
 ['Re-linking V95 계열','Candidate / no-match','Query CE + 0.25 pair BCE, hard-negative 가중, unknown label은 supervision에서 제외'],
 ['Continuity/source V129','위험도와 rivalry / prior 보존','30 epoch budget, AdamW lr0.001, weight decay0.0001, clip5; 개발 fold loss로 checkpoint 선택'],
 ['Person V137 frozen-person','Continuity를 고정하고 person만 학습','고정 60 update, AdamW lr0.001, weight decay0.0001, clip5; 새로운 validation 선택 없음'],
 ['Guard V138','학습 점수에 no-match 보존 규칙 적용','추가 학습과 새 threshold 탐색 없음'],
 ['최종 Kaggle 및 classifier 제거','동결된 모델의 비교·최적화','새 학습 없음; 정확한 출력 일치와 네 paired repeat']]),
 p('Re-linking의 no-match를 query 분류의 한 선택지로 학습하였다. 여러 positive 후보가 있으면 그 후보의 확률 질량을 합쳐 query loss를 계산한다. pair BCE는 알려진 label만 사용하며 hard negative에 가중치를 준다. 이 설계는 모든 후보가 반드시 같은 사람 중 하나라는 가정을 피한다. 원본 V95 loss는 model95.py에 남겨 두었다.'),
 eq('Lrelink = Lquery + 0.25 Lpair'),
 p('Continuity 학습은 candidate BCE, source BCE, query loss, rivalry ranking 및 verified prior 보존 항을 사용하였다. train129.py의 기본식은 L=BCE+0.5Lsource+0.5Lquery+0.5Lrank+0.02Lpositive+0.5Lkeep이다. 최종 person 단계는 continuity와 base/no-match를 고정하고 자연 예제와 identity probe의 BCE를 평균하여 학습하였다. 따라서 score 변경이 곧 매칭 성능 개선이라는 가정을 두지 않았다.'),
 p('후단 head 학습은 장면별 held-video fold를 구성하여 해당 전체 영상의 fitting 예제를 제외하였다. 다만 검출기·motion checkpoint와 여러 이전 규칙은 개발 장면을 이미 이용했고, 같은 개발 장면을 반복 분석하였다. 특정 head의 fold 분리만으로 전체 시스템이 독립 test를 거쳤다고 말할 수는 없다.'),
 p('또한 세 최종 seed는 공통 detector/motion checkpoint 위의 후단 head 변형이다. detector 전체를 세 번 독립 학습한 실험이 아니다. DanceTrack 0016과 0020을 새 tuning 입력으로 사용하지 않았으며, 본 보고서는 그 장면의 성능을 독립 검증 결과로 추가하지 않는다.'),
 p('검증에서는 알려진 입력의 IoU, assignment와 Kalman 계산, 저신뢰도 birth 금지, 확인·만료 규칙 및 reference 출력 대조를 사용하였다. 최종 동등성 검사에서는 검출 배열·순서, raw/normalized embedding, 출력 파일 hash와 native metric을 확인하였다. 생성형 AI가 코드 구성과 문서 작성을 도왔으며, 구현 범위를 “모든 알고리즘을 독립적으로 창안하였다”라고 표현하지 않는다.')]),
('8. 최종 평가 설계',[
 tab('표 4. 최종 정확도 비교의 데이터와 조건',['항목','조건'],[
 ['개발 장면','MOT17-04-FRCNN 1,050프레임(30fps), 05 837프레임(14fps), 11 900프레임(30fps)'],
 ['전체 수','2,787프레임, 전처리된 eligible GT 관측 63,910개'],
 ['검출 / 외형','공유 frozen YOLO, 640 letterbox, NMS conf0.1 / IoU0.7 / person / max1000; OSNet FP32, batch64 및 원래 tail'],
 ['공식 추적기','고정 공개 commit, track_thresh0.6, track_buffer30, match_thresh0.9, mot20=False, 원 FPS-scaled buffer'],
 ['학습·튜닝','최종 비교 중 없음. 기존 개발 장면이므로 independent test로 명명하지 않음'],
 ['Seed','20261201/2/3 전체 보고; 대표 seed20261203을 사전 지정'],
 ['자원 반복','동일 한 T4에서 A→B / B→A / B→A / A→B, 독립 프로세스 8개']]),
 p('정확도 비교는 공식 추적기와 Combined V138이 독립적으로 계산한 매 프레임 YOLO 배열의 박스, 점수 및 순서가 완전히 같은지 검사하였다. 성능 측정에서도 매번 YOLO를 새로 계산하였으며 canonical cache는 일치 확인에만 사용하였다. 검출 cache를 읽고 detector 비용을 생략한 결과를 fresh pipeline 시간으로 제시하지 않았다.'),
 eq('IDF1 = 2 IDTP / (2 IDTP + IDFP + IDFN)'),
 p('IDF1은 identity 전체 연결을, IDSW는 native CLEAR가 기록한 ID 변경을 본다. HOTA는 여러 IoU threshold에 걸친 검출·연관 품질을 결합하므로 한 지표가 좋아졌다고 다른 모든 지표가 좋아질 필요는 없다[8,9]. FP와 FN, 추적이 끊긴 횟수인 Frag도 함께 읽었다.'),
 p('GT 위치 오차는 출력 중심의 L2 거리와 예측 prior의 L2 거리를 구분하였다. prior는 source frame의 출력이 GT와 연결되고 target에서도 같은 GT가 eligible일 때 평가하며, 현재 target detection이나 성공한 match를 필수 조건으로 두지 않았다. 공통 GT/frame에 더해 source frame까지 같은 stricter subset을 따로 제시하였다. 중복 prior는 target 오차가 가장 작은 것을 고르지 않고 source gap, raw ID 순으로 정하였다.')]),
('9. 공식 ByteTrack과의 정확도 비교',[
 tab('표 5. 동일 YOLO 검출 조건의 합산 정확도. 대표 seed20261203, 본 프로젝트 실측',['지표','공식 ByteTrack','Combined V138','변화'],[
 ['FN ↓','28,557','24,519','−4,038 (−14.14%)'],['FP ↓','2,579','4,299','+1,720'],['IDSW ↓','127','132','+5'],['Frag ↓','299','496','+197'],['IDF1 ↑','59.164','64.914','+5.750점'],['HOTA ↑','46.999','52.066','+5.067점']]),
 fig('accuracy.png','그림 3. 대표 seed의 IDF1/HOTA 비교. 공식 추적기에 비해 높지만, 표 5의 FP·IDSW·Frag 증가도 함께 해석해야 한다.'),
 tab('표 6. Combined의 세 seed와 장면별 차이',['구분','IDF1','HOTA','IDSW'],[
 ['Seed20261201','65.877','52.631','128'],['Seed20261202','65.493','52.408','131'],['Seed20261203 (primary)','64.914','52.066','132'],['공식 ByteTrack','59.164','46.999','127']]),
 h('9.1. 추적 품질 개선의 실제 의미'),
 p('본 보고서에서 추적 품질 개선은 같은 YOLO 검출을 입력했을 때 더 많은 정답 사람 관측을 출력에 유지하고, 전체 시퀀스의 ID 정합성과 검출·연관 종합 점수가 높아졌다는 뜻이다. 동일한 GT 관측 63,910개에서 출력 TP는 35,353개에서 39,391개로 늘어 4,038개의 사람-프레임 관측을 더 평가상 일치시켰다. 이는 4,038명의 서로 다른 사람을 추가 발견했다는 뜻이 아니다. 동일한 사람이 여러 프레임에 나타난 관측도 각각 센다. 검출 입력이 같으므로 이 FN 감소를 YOLO 자체의 검출 성능 향상으로 해석하지 않는다.'),
 p('IDF1 상승은 전체 시퀀스에서 예측 ID와 정답 인물의 대응을 평가한 점수가 높아졌다는 뜻이며, HOTA 상승은 검출·연관을 함께 평가한 종합 점수가 높아졌다는 뜻이다[8,9]. 반면 IDSW는 개별 ID 변경을 세므로 127개에서 132개로 늘 수 있다. 따라서 개선 범위는 더 높은 관측 coverage와 전체 IDF1/HOTA이며, 모든 사람이 더 오래 끊김 없이 유지되거나 ID 변경이 줄었다는 의미는 아니다. 특히 Frag도 증가하였다. 이 결과는 전체 시스템 비교이므로 Motion MLP 또는 re-linking 하나만의 효과로 단정하지 않는다.'),
 p('세 seed 모두 IDF1/HOTA가 높았지만 IDSW는 공식 127보다 많았다. Combined IDF1의 평균±표본 표준편차는 65.428±0.485, HOTA는 52.369±0.285이다. 이는 후단 seed의 기술 통계이며 세 번의 독립 전체 pipeline 학습에 대한 신뢰구간은 아니다.'),
 p('대표 seed의 장면별 IDSW는 04에서 65→74, 05에서 46→41, 11에서 16→17이었다. 합산 +5는 +9−5+1의 결과이다. FN과 IDF1/HOTA는 세 장면 모두 개선되었지만 FP와 Frag도 세 장면 모두 증가하였다. 특히 “가림 뒤 ID switch를 모든 장면에서 줄였다”라는 결론은 이 표가 지지하지 않는다.')]),
('10. GT 위치 오차와 해석 범위',[
 tab('표 7. 공통 GT/frame 및 공통 source 조건에서의 중심 오차, 대표 seed',['비교 subset','표본 수','공식 평균 L2','Combined 평균 L2'],[
 ['출력 공통 target','34,460','9.748 px','9.706 px'],['Prior 공통 target','35,552','11.182 px','10.883 px'],['Prior 공통 target + source','34,967','10.900 px','10.740 px']]),
 p('Strict common-source prior의 RMSE는 17.026→16.762 px, 이미지 대각선 대비 평균 오차는 0.6243%→0.6137%였다. 평균 pixel 오차 감소는 약 1.47%로 크지 않다. 현재 이미지 특징을 이용하는 시스템 간 비교이므로, 이 수치만으로 순수 Kalman 예측보다 MLP 자체가 인과적으로 우수하다고 단정하지 않는다.'),
 p('공통 source prior의 34,967개 중 34,397개는 직전 관측에 대한 자체 Kalman 예측이다. 현재 visual motion이 활성인 2–4 observation-gap subset은 181개이며 평균 오차가 20.697→18.569 px였다. 5–15 bin 안의 visual-motion subset 40개에서는 25.333→20.918 px였다. 수가 적고 서로 다른 tracking state가 선택된 조건부 비교이므로 일반적인 가림 회복 성능으로 확대하지 않았다.'),
 p('Coverage도 함께 보았다. 공식 출력 TP는 35,353/63,910(55.317%), Combined는 39,391/63,910(61.635%)이다. 각자 성공한 target 전체만 따로 보면 출력 평균 오차는 오히려 10.005→10.165 px가 된다. 서로 다른 표본 집합이므로 공통 target 결과와 모순이 아니다. 따라서 오차 수치만 낮추기 위해 어려운 사람을 출력하지 않는 방식은 평가 개선으로 보지 않았다.'),
 p('관측 gap은 마지막 검출 이후의 frame 간격이며 실제 occlusion 지속 시간과 항상 같지 않다. detector 미검출, 화면 밖 이동, eligibility 또는 matching 실패가 섞일 수 있다. 본 보고서는 이를 “관측 간격”으로 표기하고, 긴 가림에 대한 확정적인 인과 설명과 구분하였다.')]),
('11. 시간 및 공간 비용 비교',[
 tab('표 8. 공식 추적기 비교 세션의 자원 비용. 네 반복의 평균',['항목','공식 ByteTrack','Combined V138'],[
 ['Full pipeline','29.540 ms/frame','122.641 ms/frame'],['Effective FPS','33.85','8.15'],['Peak allocated GPU','35.691 MiB','288.556 MiB'],['Peak reserved GPU','58.000 MiB','354.000 MiB'],['Sampled max CPU RSS','1,425.331 MiB','1,740.983 MiB']]),
 fig('costs.png','그림 4. 같은 T4 세션에서 측정한 전체 pipeline 및 GPU/CPU 메모리. 각 비용이 커진 사실을 정확도 개선과 별도로 보고한다.'),
 p('Combined는 네 쌍 모두에서 느렸고, 평균 pipeline latency 비율은 약 4.15배였다. OSNet appearance 단계가 약 71.05 ms/frame으로 전체의 57.9%를 차지하였다. tracker update만의 시간은 23.40 ms이며 appearance 추출을 제외하므로 이것만을 전체 tracking 속도로 제시하지 않았다. 공식 arm에는 불필요한 V138 motion/ranker/OSNet을 GPU에 올리지 않았다.'),
 p('동일한 per-frame CUDA synchronization을 사용하고 image I/O, 전처리, 전송, fresh YOLO/NMS 및 필요한 모든 모듈과 worker 대기를 시간에 포함하였다. 모델 로딩, warmup, 출력·hash 기록, GT 평가와 메모리 관찰은 frame timer 밖에 두었다. 각 장면 첫 10프레임만 latency summary에서 제외했으며 정확도와 GPU peak에는 포함하였다.'),
 p('GPU allocated와 reserved는 전체 device/context VRAM 사용량과 다르다. RAM은 sampled RSS와 process-lifetime highwater를 구분하였다. state 메모리에는 모델·cache·export log를 제외하고, 고정 길이 history뿐 아니라 남아 있는 alias/map도 포함하였다. 따라서 “메모리 사용량”이라고 하나의 숫자로 모두 합쳐 비교하지 않았다.'),
 p('이론적으로 고정 차원 Kalman 연산은 트랙 수 T에 대하여 O(T), 후보 행렬 계산은 후보 수 T×D에 비례한다. 정사각 dense Hungarian 문제의 보수적인 비용은 n=max(T,D)에 대하여 O(n³)로 설명할 수 있지만, 실제 다단계 pool·gate·구현에 따라 달라진다. Combined는 여기에 검출 crop 수에 따른 OSNet과 learned scoring 및 메모리 조회를 추가한다. 네 번의 실측 시간만으로 asymptotic complexity가 더 낮다고 주장하지 않았다.')]),
('12. 출력 보존 classifier 제거 실험',[
 p('OSNet eval forward는 512차원 embedding을 반환한 뒤 종료하므로 classification layer가 실행되지 않는다[7]. 코드와 checkpoint를 확인한 결과 classifier는 4,101×512 weight와 4,101 bias, 총 8,415,252 byte(8.025410 MiB)의 FP32 파라미터를 가지고 있었다. strict CPU checkpoint load 이후 그 module만 Identity로 바꾸고 GPU로 옮겼다. 새 학습, CPU offload 또는 batch/precision 변경은 하지 않았다.'),
 tab('표 9. 별도 동일-T4 세션에서 Combined와 classifier 제거만 비교',['항목','원래 Combined','Classifier 제거','변화'],[
 ['Full pipeline','123.274 ms','123.141 ms','−0.108%'],['Peak allocated GPU','275.446 MiB','268.779 MiB','−6.667 MiB'],['Peak reserved GPU','354.000 MiB','338.000 MiB','−16.000 MiB'],['Sampled max CPU RSS','1,742.700 MiB','1,761.787 MiB','+19.087 MiB']]),
 fig('classifier.png','그림 5. Classifier 제거 ablation의 같은 세션 결과. 두 GPU 지표는 서로 중복되는 측정이므로 절감량을 더하지 않는다.'),
 p('2,787프레임과 세 seed, 총 8,361 frame/seed 쌍에서 batch 입력·순서, raw embedding, 정규화 vector, 최종 출력과 확인한 Kalman/alias state가 일치했다. classifier 호출은 0회였고 active weight hash도 같았다. 네 성능 쌍 모두에서 GPU allocated는 6.667 MiB, reserved는 16 MiB 줄었다.'),
 p('반면 pipeline 시간은 두 쌍에서 빨라지고 두 쌍에서 느려졌다. 변화율은 +0.568%, +0.228%, −0.316%, −0.906%이다. 평균 −0.108%만으로 유의한 speedup을 주장하지 않는다. CPU RSS는 네 쌍 모두에서 증가하여 평균 약 19.09 MiB 높았다. 이미 실행되지 않던 classifier를 삭제한 실험이므로 주된 계산량이 줄어든 것은 아니다.'),
 p('표 8과 표 9는 서로 다른 T4 세션이다. 표 9의 감소율은 그 세션의 baseline 275.446 MiB를 기준으로 계산해야 한다. 이전 표의 288.556 MiB 또는 공식 시간 29.540 ms와 직접 묶어 새로운 동일 세션 비율을 만들지 않았다. 부동소수점의 batch/연산 조건 변화는 수치 차이를 만들 수 있으므로[12], 정확한 동등성 확인 없이 FP16, 작은 batch 또는 다른 resize를 같은 최적화로 포함하지 않았다.')]),
('13. 실패 사례와 교수 피드백에 대한 분석',[
 fig('failure.png','그림 6. Scene05 seed2 학습 prefix에서 확인한 source-ID 선점 사례. 개별 frame/ID를 차단한 실험은 원인 진단용이며 실제 배포 규칙에 넣지 않았다.'),
 p('V137 frozen-person의 Scene05 seed2 분석에서 frame283의 new64→old57 연결은 기존 advantage −0.064810이 person 보정 뒤 +0.036920으로 바뀌어 허용되었다. 이후 frame286에서는 old57이 이미 alias에 사용되어 new67의 후보가 되지 못했고, old61로 연결되면서 native GT26에 추가 ID switch가 생겼다. 후보의 외형 점수가 충분하지 않은 문제와, 후보가 이미 다른 출력에 예약된 문제를 구분할 필요가 있었다.'),
 p('진단에서 frame283의 연결만 건너뛰면 prefix 결과가 원래 reference로 돌아왔고, frame286에서 잘못 보이는 fallback 하나만 건너뛰는 것으로는 switch가 사라지지 않았다. frame283 pair의 보수적인 학습 label은 unknown이었으며, 사후 결과를 보고 강제로 wrong-person label로 바꾸지 않았다. V138 guard는 이 특정 frame/ID를 쓰는 대신, 기존 no-match 판단을 person 보정만으로 뒤집지 않는 일반 규칙으로 만들었다. 이 학습 prefix의 회귀를 막은 것이지 공식 ByteTrack보다 모든 ID switch를 줄였다는 증거는 아니다.'),
 p('학습을 더 오래 하거나 loss가 내려가면 반드시 추적 지표가 좋아지는 것도 아니었다. 일부 continuity refit/protection 실험은 fitting margin을 개선했지만 held development 출력이 같거나 필요한 재연결이 거절되었다. V138은 학습 모듈이 존재하는 모델이면서 동시에 고정된 제약을 포함하는 시스템이다. 이 둘의 역할을 분리하여 보고하였다.'),
 tab('표 10. 피드백 항목과 확인한 증거',['피드백','수행한 내용','남은 한계'],[
 ['모듈 직접 구현·역할 검증','자체 KF/IoU/할당/생명주기, 함수·reference 대조','AI 지원과 기존 알고리즘 활용을 구분'],
 ['역전파 신경망 활용','공유 P3 Motion MLP와 ID 관련 head, gradient audit','최종 metric까지 end-to-end 미분하지 않음'],
 ['위치와 GT 비교','공통 target/source prior, 오차와 coverage','현재 특징을 보는 보정, 독립 MLP 효과 아님'],
 ['공식 모델과 비용 비교','동일 검출, 단일 T4, 네 paired repeat','학습·pipeline 구조 차이를 모두 인과 분해하지 못함'],
 ['가림 뒤 ID 유지','잘못된 source 선점·no-match·eligibility 분석','일반화된 occlusion-duration 실험과 독립 검증은 부족']])]),
('14. 결론과 한계',[
 p('본 프로젝트에서는 사전학습 검출기와 외형 모델 위에 추적의 핵심 모듈을 구성하고, 공유 특징 기반 motion과 ID 재연결을 학습하였다. 동일 YOLO 검출 조건의 개발 장면 비교에서 IDF1/HOTA와 FN은 개선되었지만, FP·IDSW·Frag 및 자원 비용이 증가하였다. 따라서 결과는 정확도와 비용 사이의 tradeoff로 결론 내리는 것이 적절하다.'),
 p('Classifier 제거는 테스트한 모든 출력과 정확도를 보존하는 GPU 메모리 최적화로 확인하였다. 이것을 새로운 학습 성능 향상이나 실시간 처리 달성이라고 부르지 않는다. 메모리 우선의 구현에는 이 변형을 사용할 수 있지만, CPU RAM 증가와 runtime이 거의 같다는 사실도 함께 적어야 한다.'),
 p('중요한 한계는 반복 사용한 개발 데이터, 공유 detector/motion checkpoint, 적은 일부 recovery subset, GT teacher-forcing과 추론 입력 차이, 그리고 서로 다른 tracker state 및 출력 geometry이다. 네 paired repeat는 자원 측정의 기술 통계이며 통계적 유의성이나 새로운 데이터의 일반화를 보장하지 않는다.'),
 p('다음 단계에서는 모델을 계속 고르는 대신 설정을 고정하고 사용하지 않은 labeled sequence에서 평가해야 한다. 속도를 개선하려면 여전히 가장 큰 appearance 단계의 CPU crop 준비와 GPU 추론을 제한된 buffer로 겹치는 방식을 별도 검증할 수 있다. 이 경우에도 같은 batch와 출력·메모리 안전성 검사를 통과한 결과만 채택해야 한다.'),
 p('이번 과제를 통해 위치가 가까운 후보를 고르는 것, 같은 사람처럼 보이는 후보를 구분하는 것, 올바른 이전 ID를 유지하는 것이 서로 다른 문제임을 확인하였다. 구현을 직접 설명할 수 있도록 각 입력·loss·규칙과 검증 결과를 소스에 연결해 정리한 점이 본 프로젝트의 주요 학습 성과이다.')]),
('부록 A. 코드와 재현 자료',[
 p('프로젝트 저장소 URL은 표지와 참고문헌 [13]에 기재하였다. 최종 소스 추가 패키지는 final_2026 경로를 기준으로 정리하였다. portable_assets/code는 실제 최종 추론 모듈, experiments는 정확도/비용 비교 및 classifier 제거 검사, notebooks는 Kaggle 실행 진입점, verified_results는 검증된 표와 프로토콜이다. SOURCE_MAP.md에 식과 코드의 대응을 정리하였다.'),
 tab('표 A1. 보고서 설명과 파일의 대응',['설명','주요 파일'],[
 ['KF / IoU / 할당','portable_assets/code/kalman.py, assignment.py'],
 ['단계별 matching / lifecycle','portable_assets/code/tracker84.py, size_tracker.py'],
 ['공유 P3 motion / 학습','model82.py, shared_model.py; historical_workspace/.../shared_feature_joint_v82/train82.py'],
 ['Candidate / no-match / alias','model95.py, features95.py, decoder96.py'],
 ['Continuity / person / guard','model129.py, model135.py, model137.py, run_colab.py'],
 ['Classifier 제거 / 동등성','experiments/kaggle_osnet_classifier_v159/classifier_variant.py, classifier_proof.py'],
 ['실행 절차','notebooks/V138_vs_Official_ByteTrack_Kaggle_T4.ipynb 및 V138_OSNet_NoClassifier_Kaggle_T4.ipynb']]),
 p('추론 재현에는 원 실험의 V138_T4_Assets.zip과 V138_T4_Images.zip 또는 같은 hash의 복사본이 추가로 필요하다. 코드 패키지는 전체 MOT 이미지·GT·학습 가중치를 GitHub 본문에 재배포하지 않는다. 따라서 코드 공개와 모든 대용량 원자료의 공개를 같은 의미로 표현하지 않았다. 각 모델 파일 경로와 원 artifact checksum은 manifest와 FILES_SHA256에 남겨 두었다.'),
 p('역전파 학습의 원본 source는 historical_workspace에 보관하였다. 이 archive에는 과거 cache 경로나 workspace를 참조하는 단계별 코드도 있으며, 현재 노트북만으로 모든 과거 실험을 처음부터 한 번에 재학습할 수 있다고 주장하지 않는다. 실행 진입점은 portable Kaggle notebook이다. 미완성 과거 snapshot은 별도 archive note로 구분하였다.'),
 p('Kaggle에서 notebook을 import하고 기존 private assets dataset을 Add Input으로 연결한다. T4×2 환경에서 CUDA_VISIBLE_DEVICES=0으로 한 장만 보이게 한 뒤 위에서 아래로 실행한다. 원 파일 2,914개를 검증하고, forward 출력이 고정된 다음에 GT 평가를 수행한다. 결과 ZIP에는 실행 순서, 환경, source/model/input/output hash, 각 repeat의 trace와 메모리 표가 포함된다.'),
 p('원본 알고리즘·사전학습 모델·데이터셋·평가 도구는 참고문헌 및 THIRD_PARTY 문서에 출처를 남겼다. 생성형 AI는 코드 및 문서 작성과 검사에 보조적으로 사용하였다. 제출자는 코드가 실행하는 범위, 실제 측정값, 아직 검증하지 못한 일반화 및 인과 설명을 구분하여 제시한다.')])
]

if __name__=='__main__':
    (HERE/'content.json').write_text(json.dumps(dict(title=TITLE,subtitle=SUBTITLE,abstract=ABSTRACT,github=GITHUB,sections=SECTIONS,references=REFERENCES),ensure_ascii=False,indent=2))
