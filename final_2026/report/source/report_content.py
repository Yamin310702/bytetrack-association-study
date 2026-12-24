"""Student-voice Korean report; measurements retained from verified project results."""

from pathlib import Path

import json

HERE=Path(__file__).resolve().parent

GITHUB='https://github.com/Yamin310702/bytetrack-association-study'

TITLE='가림 상황의 ID 유지를 위한 모듈형 다중 객체 추적 시스템 구현과 분석'

SUBTITLE='동일 검출 조건의 ByteTrack 비교와 출력 보존 GPU 메모리 최적화'

KOREAN_SUMMARY='이 프로젝트는 가려졌다가 다시 나타난 사람에게 이전 ID를 유지할 수 있는지 확인하는 데서 시작했다. ByteTrack의 낮은 점수 박스 실험을 거쳐, 사전학습 YOLOv8n과 OSNet에 자체 Kalman 필터, 단계별 매칭, 공유 특징 Motion MLP와 학습 기반 ID 재연결을 결합했다. 같은 YOLO 검출을 사용한 MOT17 개발 장면 04·05·11의 2,787프레임에서 대표 seed의 IDF1은 59.164→64.914, HOTA는 46.999→52.066으로 높아졌고 FN은 28,557→24,519로 줄었다. 반면 IDSW·FP·Frag와 실행 비용은 증가했다. 별도 T4 실험에서는 사용되지 않는 OSNet classifier만 제거해 출력과 정확도를 유지하면서 GPU 메모리를 줄였다. 이 보고서는 구성과 학습 방법뿐 아니라 잘못된 ID 재연결을 분석한 과정, 최종 결과의 한계와 실제 환경에서 확인할 다음 과제를 함께 정리한다.'

ENGLISH_ABSTRACT='This project began with a question: can a tracker retain a person’s previous ID after occlusion? Starting from ByteTrack’s low-score association, I assembled a custom Kalman filter and staged tracker with pretrained YOLOv8n and OSNet, a shared-feature motion MLP, and learned ID re-linking. Using identical YOLO detections on 2,787 frames from previously used MOT17 development scenes 04, 05, and 11, primary-seed IDF1 increased from 59.164 to 64.914 and HOTA from 46.999 to 52.066; FN decreased from 28,557 to 24,519. ID switches, false positives, fragmentation, and runtime increased. A separate T4 experiment removed the unused OSNet classifier while preserving measured outputs and accuracy and reducing GPU memory. The report explains the implementation, training, difficulties in interpreting and correcting ID errors, and the remaining work before validation in a real environment.'

ABSTRACT=(KOREAN_SUMMARY,)

REFERENCES=[('[1] Y. Zhang, P. Sun, Y. Jiang, D. Yu, F. Weng, Z. Yuan, P. Luo, W. Liu, and X. Wang, “ByteTrack: Multi-Object Tracking '
  'by Associating Every Detection Box,” European Conference on Computer Vision (ECCV), 2022.',
  'https://arxiv.org/abs/2110.06864'),
 ('[2] A. Bewley, Z. Ge, L. Ott, F. Ramos, and B. Upcroft, “Simple Online and Realtime Tracking,” IEEE International '
  'Conference on Image Processing (ICIP), 2016.',
  'https://arxiv.org/abs/1602.00763'),
 ('[3] N. Wojke, A. Bewley, and D. Paulus, “Simple Online and Realtime Tracking with a Deep Association Metric,” IEEE '
  'International Conference on Image Processing (ICIP), 2017.',
  'https://arxiv.org/abs/1703.07402'),
 ('[4] Ultralytics, “YOLOv8 Documentation” and ultralytics software. 본 실험의 설치 버전: 8.4.220. 접속일: 2026-12-24.',
  'https://docs.ultralytics.com/models/yolov8/'),
 ('[5] K. Zhou, Y. Yang, A. Cavallaro, and T. Xiang, “Omni-Scale Feature Learning for Person Re-Identification,” IEEE/CVF '
  'International Conference on Computer Vision (ICCV), 2019.',
  'https://openaccess.thecvf.com/content_ICCV_2019/html/Zhou_Omni-Scale_Feature_Learning_for_Person_Re-Identification_ICCV_2019_paper.html'),
 ('[6] FoundationVision, “ByteTrack” official source repository. 비교 소스 고정 commit: d1bf0191adff59bc8fcfeaa0b33d3d1642552a99. '
  '접속일: 2026-12-24.',
  'https://github.com/FoundationVision/ByteTrack'),
 ('[7] K. Zhou et al., “deep-person-reid” software repository. OSNet x0.25 및 MSMT17 사전학습 특징 추출기를 사용. 접속일: 2026-12-24.',
  'https://github.com/KaiyangZhou/deep-person-reid'),
 ('[8] J. Luiten, A. Osep, P. Dendorfer, P. Torr, A. Geiger, L. Leal-Taixé, and B. Leibe, “HOTA: A Higher Order Metric for '
  'Evaluating Multi-Object Tracking,” International Journal of Computer Vision, vol. 129, pp. 548–578, 2021.',
  'https://arxiv.org/abs/2009.07736'),
 ('[9] J. Luiten et al., “TrackEval” evaluation software repository. HOTA, CLEAR 및 Identity 평가 구현을 참조. 접속일: 2026-12-24.',
  'https://github.com/JonathonLuiten/TrackEval'),
 ('[10] P. Dendorfer et al., “MOTChallenge: A Benchmark for Single-Camera Multiple Target Tracking,” International Journal '
  'of Computer Vision, 2021.',
  'https://doi.org/10.1007/s11263-020-01393-0'),
 ('[11] MOTChallenge, “MOT17 Dataset.” 접속일: 2026-12-24.', 'https://motchallenge.net/data/MOT17/'),
 ('[12] PyTorch Contributors, “Numerical Accuracy” and “CUDA Semantics,” PyTorch Documentation. 접속일: 2026-12-24.',
  'https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html')]

SECTIONS=[('1. 연구 배경과 목표',
  [('p',
    '이번 프로젝트는 사람이 다른 사람에게 가려졌다가 다시 나타날 때, 추적기가 이전 ID를 계속 사용할 수 있는지 궁금해서 시작했다. 처음에는 ByteTrack 논문을 읽고 공개 코드를 실행하면서, 낮은 점수의 검출 '
    '박스를 버리지 않고 다시 연결하는 방법을 확인했다[1]. 이후에는 기준값을 바꾸는 실험에서 더 나아가, 검출과 예측, 매칭, 트랙 관리가 각각 어떤 역할을 하는지 직접 구현하며 살펴보았다.'),
   ('p',
    '초기 목표는 낮은 신뢰도의 박스를 활용해 놓치는 사람을 줄이면서 ID를 유지하는 것이었다. 그러나 기준값을 낮추면 미검출(FN)이 줄어도 오탐지(FP)가 늘었고, 위치가 가까운 박스를 골라도 다른 사람과 연결되는 '
    '경우가 남았다. 교수님 피드백을 바탕으로 Kalman 필터, Hungarian 할당, 두 단계 매칭과 트랙 생명주기를 NumPy 중심으로 구성하고, 각 단계의 입력과 출력을 확인했다.'),
   ('p',
    '그다음에는 사전학습 YOLOv8n 검출기와 OSNet 외형 특징을 사용하고, YOLO 내부 특징으로 위치를 보정하는 Motion MLP와 이전 ID를 다시 연결하는 작은 신경망을 추가했다. 최종 구성은 이 학습 '
    '모듈들을 기존 추적 과정에 결합한 Combined V138이다. 이 보고서는 처음의 단순한 매칭 실험이 이 구성으로 이어진 과정과, 실제로 좋아진 부분과 해결하지 못한 부분을 함께 정리한다.'),
   ('table',
    {'caption': '표 1. 프로젝트에서 구성한 부분과 기존 연구를 사용한 부분',
     'headers': ['구분', '사용·구현 내용'],
     'rows': [['사전학습 모듈 사용', 'YOLOv8n 검출기[4], OSNet 외형 특징 추출기[5,7]'],
              ['직접 구성한 추적 모듈', 'NumPy Kalman filter, IoU, Hungarian 기반 할당, 단계별 matching, confirm/lost/삭제 규칙'],
              ['역전파 학습 모듈',
               '공유 P3 Motion MLP, motion–appearance score 보정, candidate/no-match, continuity/source/person head'],
              ['고정 추론 규칙', 'V138 no-match 보존 guard, alias 충돌 방지, 후보 eligibility와 생명주기'],
              ['검증·분석', '공식 ByteTrack 동일 검출 비교[6], native TrackEval[9], GT 위치 오차, T4 자원 측정, 실패 개입 실험']]}),
   ('p',
    'YOLOv8n과 OSNet은 공개된 모델을 사용했다. 프로젝트에서 구성한 부분은 추적 모듈, 학습할 특징과 손실, ID 재연결 규칙 및 평가 과정이다. V138은 이 최종 실험 구성을 구분하기 위한 버전명으로 '
    '사용한다.')]),
 ('2. 관련 연구와 비교 기준',
  [('p',
    '관련 연구를 이해할 때에는 위치 예측과 사람 구분의 역할을 나누어 보았다. SORT는 Kalman 필터와 Hungarian 할당을 결합하고[2], Deep SORT는 여기에 외형 특징을 더한다[3]. 이 구분을 '
    '참고해 기본 추적기를 구성한 뒤, 위치만으로 구분하기 어려운 후보에 외형과 학습된 점수를 사용했다.'),
   ('p',
    'ByteTrack은 높은 점수의 검출로 먼저 연결한 뒤, 연결되지 않은 트랙에 낮은 점수의 검출을 한 번 더 사용한다[1]. 최종 비교에는 공식 ByteTrack 코드를 특정 commit으로 고정해 '
    '사용했다[6]. 검출 입력은 두 추적기 모두 같은 YOLO 결과로 맞췄다. 따라서 비교 대상은 동일 검출 조건의 공식 추적기이며, 원 논문의 YOLOX benchmark와는 실험 조건이 다르다.'),
   ('p',
    'YOLOv8n은 사람의 위치와 검출 점수를 얻는 데 사용했다[4]. 외형을 비교할 때에는 공개 MSMT17 사전학습 OSNet x0.25를 동결해 512차원 벡터를 얻었다[5,7]. 이 벡터와 최근 관측 이력을 '
    '트랙별로 저장하여, 다시 나타난 사람이 과거의 누구와 비슷한지 판단하는 데 활용했다.'),
   ('p',
    '평가에는 TrackEval의 HOTA, CLEAR 및 Identity 구현을 사용했다[8,9]. IDF1과 HOTA뿐 아니라 FN, FP, ID 변경 횟수(IDSW), 추적 끊김 횟수(Frag)를 함께 확인했다. '
    '한 점수만 보면 회복한 관측이 늘어난 효과와 잘못 연결한 비용을 놓칠 수 있기 때문이다. 평가는 전체 시퀀스 단위로 수행했다.'),
   ('p', '데이터는 MOTChallenge의 MOT17을 사용했다[10,11]. 장면 이름의 FRCNN은 원 데이터의 식별명이며, 이 보고서의 최종 비교에서는 공유된 YOLO 검출 결과를 입력했다.')]),
 ('3. 전체 구조와 정보 흐름',
  [('fig',
    {'name': 'architecture.png',
     'caption': '그림 1. Combined V138의 추론 경로. 실선은 추론 데이터 흐름이며 GT는 추론 입력에 포함되지 않는다. 구현 모듈의 관계를 정리한 그림이다.'}),
   ('p',
    '현재 프레임을 YOLO에 입력하면 사람 박스, 검출 점수와 stride-8 P3 특징을 얻는다. 사람 박스를 잘라 OSNet에 넣으면 외형 벡터가 나온다. 기존 트랙의 예측 위치와 외형 이력을 현재 검출과 비교해 '
    '연결하고, 새 트랙이 확인되면 과거 ID를 이어받을 수 있는지도 별도로 판단한다.'),
   ('p',
    '이 과정을 두 부분으로 나누었다. 앞부분은 기존 트랙과 현재 검출을 연결하고 트랙을 생성·확인·소실 처리한다. 뒷부분인 ID 재연결은 확인된 새 트랙에 과거 ID를 다시 붙일지 결정한다. 예를 들어 내부 '
    'track 42를 과거 ID 17과 연결하면 출력에는 17을 표시한다. 이때 박스 위치와 검출 점수는 그대로 유지한다.'),
   ('p',
    '학습 단계에서는 선택한 YOLO 층과 Motion MLP를 함께 업데이트했다. 최종 비교를 실행할 때에는 모든 신경망의 가중치를 고정했다. 실행 중 바뀌는 것은 Kalman 상태와 외형 이력, ID 연결 '
    '기록이며, 영상마다 신경망을 다시 학습하는 방식은 아니다.')]),
 ('4. 기본 추적 모듈의 구현',
  [('sub', '4.1. Kalman 예측과 보정'),
   ('p',
    '자체 Kalman 필터는 중심과 크기, 그 변화량을 x=[cx,cy,w,h,vx,vy,vw,vh]로 저장한다. 관측은 z=[cx,cy,w,h]이다. 한 프레임 동안 현재 속도가 유지된다고 가정하고 다음 위치를 '
    '예측한다. 공식 ByteTrack도 같은 상수 속도 가정을 사용하지만, 너비 w 대신 종횡비 a=w/h를 상태로 사용한다[6].'),
   ('eq', 'x⁻ = F x,    P⁻ = F P Fᵀ + Q'),
   ('eq', 'S = H P⁻ Hᵀ + R,    K = P⁻ Hᵀ S⁻¹,    x = x⁻ + K(z − Hx⁻)'),
   ('p',
    '예측 위치와 실제 검출 사이의 차이를 residual로 계산하고, 상태와 관측의 불확실성을 반영한 Kalman gain으로 보정한다. 역행렬을 직접 만들지 않고 선형방정식을 풀었으며, 공분산은 Joseph 형태로 '
    '갱신한 뒤 대칭화했다. Q와 R에 사용할 잡음의 표준편차는 box 높이에 비례해 정했다. 검출이 없는 프레임에서는 예측만 수행한다. 이 계산은 kalman.py에 구현했다.'),
   ('p', '너비 예측의 차이는 다음 식으로 볼 수 있다. 자체 구현은 w와 h를 각각 예측하지만, 공식 구현은 a와 h를 예측한 뒤 너비를 복원한다.'),
   ('eq', '자체: w′ = w + vw,    h′ = h + vh'),
   ('eq', '공식: a′ = a + va,    h′ = h + vh,    w′ = a′h′'),
   ('p',
    '정상 추적 상태의 설명용 예로 w=40, h=100, vw=0, vh=10, va=0을 가정하면 자체 예측은 너비 40·높이 110이고, 공식 표현에서는 a=0.4이므로 너비 44·높이 110이 된다. 중심이 '
    '같아도 박스 크기가 달라 IoU가 달라질 수 있다는 뜻이다. 이것만으로 어느 필터가 항상 더 정확한지는 알 수 없다.'),
   ('p',
    'Lost 트랙을 다루는 방식도 구분했다. 공식 추적기는 lost 상태에서 높이 속도 vh를 0으로 두고 예측한다. 자체 추적기는 필터 예측을 유지하되, 매칭에 사용할 박스 크기는 마지막 관측 크기로 고정한다. 이 '
    '처리는 Kalman 상태 자체를 바꾸는 것이 아니라 매칭용 박스를 구성하는 규칙이다.'),
   ('sub', '4.2. 후보 matching과 트랙 생명주기'),
   ('eq', 'IoU(A,B) = area(A∩B) / area(A∪B)'),
   ('p',
    '검출 점수가 0.60 이상이면 high, 0.10 이상 0.60 미만이면 low로 나누었다. 기존 트랙과 high 박스를 먼저 연결한 뒤 남은 low 박스를 사용한다. 자체 추적기의 최소 IoU는 high에서 '
    '0.30, low와 short-gap recovery에서 0.50이다. 공식 코드의 cost threshold와는 정의가 다르므로 숫자만 직접 비교하지 않았다.'),
   ('table',
    {'caption': '표 2. 최종 자체 추적기의 처리 순서',
     'headers': ['순서', '규칙'],
     'rows': [['High matching', '확인된 기존 트랙과 high 검출을 먼저 연결한다.'],
              ['Low matching', '직전 프레임에서 관측된 미연결 confirmed 트랙에 low 검출을 연결한다.'],
              ['Short-gap recovery', '이전 관측 이후 missing frame이 1–4인 retained confirmed 트랙에 남은 low 박스를 연결한다.'],
              ['Tentative confirmation', '남은 high 박스로 이전 프레임 tentative 트랙을 확인한다. 실패한 tentative 트랙은 유지하지 않는다.'],
              ['Birth / lost / expiry',
               '남은 high 박스로 새 트랙을 만든다. 첫 프레임은 바로 출력하고, 이후 새 트랙은 확인을 기다린다. confirmed 미연결 트랙은 lost로 두며 FPS에 따른 보존 한도를 '
               '적용한다.']]}),
   ('p',
    'Low 박스만으로 새 트랙을 만들지는 않았다. 첫 프레임 이후에 만들어진 트랙은 다음 high 관측으로 확인될 때까지 기다린다. 자체 추적기의 출력 박스는 연결된 검출 박스이고, 공식 ByteTrack은 '
    'Kalman 상태에서 얻은 박스를 출력한다. 이처럼 매칭 순서, 확인 규칙과 출력 방식이 함께 다르므로 최종 FN 차이를 한 모듈만의 효과로 해석하지 않았다.')]),
 ('5. YOLO 공유 특징과 Motion MLP 학습',
  [('fig',
    {'name': 'motion_training.png',
     'caption': '그림 2. V82 공유 특징 motion head와 학습 신호. 점선 역방향 화살표는 학습 때만 사용된다. NMS, Hungarian, Kalman 및 최종 tracking metric을 '
                '통과하는 end-to-end 미분은 하지 않는다.'}),
   ('p',
    'Motion MLP에는 이전과 현재 프레임의 YOLO P3 특징을 사용했다. 이전 박스를 폭·높이의 두 배 영역으로 넓히고, 두 특징 맵의 3×3 위치를 bilinear sampling한다. 각 영역을 평균하면 '
    '64차원이 된다. 정규화한 이전 특징, 현재 특징과 두 특징의 차이를 합친 192차원에 중심·크기·시간 간격 5차원을 더해 총 197차원으로 구성했다. 실제 연산은 grid_sample이다.'),
   ('eq', 'u = [normalize(old), normalize(new), normalize(new)−normalize(old), cx,cy,w,h,Δt]'),
   ('eq', 'd = 2 tanh(MLP₁₉₇→₆₄→₃₂→₂(u)),    L = Ldet + SmoothL1(d, dGT)'),
   ('p',
    'MLP의 숨은 층에는 ReLU를 사용하고 마지막 출력은 2×tanh로 제한했다. 출력 이동량은 이전 박스의 폭과 높이를 기준으로 정규화한다. dGT는 이동량 정답으로 loss 계산에만 사용한다. 학습에는 GT '
    '이전 박스를, 실행에는 과거 track 박스를 사용하므로 학습 입력과 실제 입력 사이에 차이가 남는다.'),
   ('p',
    '공유 특징 motion 실험(V82)은 같은 초기 상태에서 YOLO를 동결한 조건과 선택 층을 함께 학습한 조건을 각각 2 epoch, 96 update 진행했다. AdamW learning rate는 '
    'motion 0.001, YOLO 0.00001이며 weight decay는 0.0001이다. YOLO 층 9,15,18,21,22를 선택했고 BatchNorm 통계와 DFL 적분 가중치는 고정했다. 최종 '
    'epoch 2를 미리 정해 사용했다.'),
   ('p',
    '실제로 역전파가 이루어졌는지 gradient도 확인했다. Motion loss만 계산했을 때에는 YOLO 층 9와 15에 gradient가 생겼고, detection loss까지 더하면 선택한 모든 층에서 '
    'gradient가 확인되었다. 함께 학습한 조건에서는 YOLO state tensor 90개가 바뀌었으며, YOLO를 동결한 조건에서는 변화가 없었다.'),
   ('eq', 'cused = 0.75 cKalman + 0.25 cvisual'),
   ('p',
    '최종 구성은 자체 Kalman 예측에 visual motion을 0.25 비율로 더하는 방식이다. Missing frame이 1–4인 retained lost 트랙의 매칭 중심에만 적용하고, Kalman '
    '상태·공분산이나 최종 출력 박스를 덮어쓰지는 않는다. 현재 프레임의 특징을 보므로, 이 모듈의 역할은 현재 영상을 보지 않는 미래 예측보다 매칭 전 위치 보정에 가깝다.')]),
 ('6. 외형 메모리와 학습 기반 ID 재연결',
  [('sub', '6.1. 기본 matching의 motion-appearance score 보정'),
   ('p',
    '기본 매칭에는 위치와 외형을 함께 판단하는 작은 신경망을 사용했다. Pair 18차원과 query 9차원을 받는 기존 ranker 위에 motion, appearance, context와 query 보정 '
    'head를 붙였다. 구조는 각각 11→16→1, 6→16→1, 8→8→1, 9→16→1이며 숨은 층은 ReLU이다. Context head의 sigmoid 출력 α로 motion과 appearance 보정의 '
    '비중을 정한다. 이 부분은 seed20261201 checkpoint를 공통으로 고정해 사용했다.'),
   ('eq', 'sassoc = sbase + α m(pmotion) + (1−α) a(pappearance) − r(q),    α = σ(g(pcontext))'),
   ('p',
    '이 score fusion과 앞 절의 위치 보정은 서로 다른 단계다. 위치 보정은 매칭 전에 예측 중심을 바꾸고, score fusion은 IoU gate를 통과한 후보의 연결 점수를 바꾼다. 최종 구성의 '
    'gate_mode는 baseline이며, Mahalanobis gate나 별도의 gate 확대 규칙은 채택하지 않았다.'),
   ('sub', '6.2. 외형 메모리와 candidate/no-match 입력'),
   ('p',
    'OSNet의 512차원 외형 벡터는 L2 정규화한 뒤 트랙별로 저장했다[5,7]. 대표 외형인 EMA는 이전 값 0.9와 새 값 0.1을 합쳐 다시 정규화한다. 최적화 후에는 최근 high 관측 2개와 '
    'source context 이력 12개 등 필요한 기록만 유지했다. 따라서 사람 사진 전체를 계속 저장하는 구조는 아니지만, ID 연결 기록까지 모두 상수 크기로 제한한 것은 아니다.'),
   ('p',
    'ID 재연결에서는 새 트랙과 과거 ID의 외형 유사도, 위치 겹침, 상대 거리, 크기 비율, 관측 간격, 점수와 메모리 준비 상태를 사용한다. Pair 입력은 26차원, 후보 집합을 요약한 query 입력은 '
    '12차원이다. Candidate head(26→16→1)와 no-match head(12→8→1)는 숨은 층에 ReLU를 사용한다. 하나는 후보별 연결 점수, 다른 하나는 연결을 보류할 점수를 출력한다. 두 '
    '출력은 확률이 아닌 logit이다.'),
   ('eq', 'Aij = candidate_logit(i,j) − no_match_logit(i) − bias'),
   ('p',
    'Candidate 점수가 no-match와 bias를 넘을 때 연결의 이득이 있다고 본다. Bias는 seed 20261201/2/3에서 각각 1/0/2로 고정했다. 점수가 충분해도 이미 사용 중인 ID, '
    '시간적으로 겹치는 track과 이미 연결한 alias는 제외한다. 여러 새 트랙이 같은 old ID를 요구하면 no-match를 포함한 전역 할당으로 정한다.'),
   ('sub', '6.3. 정체성과 이전 ID 연속성의 분리'),
   ('p',
    '실험 중에는 같은 사람처럼 보이는 것과 그 사람에게 특정 old ID를 돌려주는 것이 다른 문제임을 확인했다. 그래서 pair 26, query 12, source history 18, rivalry 8을 합친 '
    '64차원 context를 만들었다. Source 이력은 18→16→8로 요약하고, continuity risk는 context와 합친 72→24→1로 계산한다. Person head는 64→16→1이다. '
    'Continuity/source 부분은 2,226개, 추가 person head는 1,057개 파라미터이다.'),
   ('eq', 'sprior = sbase − 4σ(zcontinuity),    sfused = sbase − 4σ(zcontinuity − tanh(zperson))'),
   ('p',
    'V138 guard는 먼저 person 보정 전 advantage를 확인한다. A0 = sprior − no_match − bias가 0 이하이면 sguard = min(sfused, sprior)를 사용하고, '
    '나머지에는 sfused를 사용한다. 쉽게 말해 이전에 거절한 연결을 person 점수만으로 새로 허용하지 않도록 한 것이다. Guard 자체는 학습하지 않는 고정 규칙이다. 이미 양수인 잘못된 후보까지 모두 '
    '막지는 못한다.')]),
 ('7. 학습 조건과 모듈 검증',
  [('table',
    {'caption': '표 3. 최종 구성으로 이어진 학습 단계와 검증 범위',
     'headers': ['단계', '학습 내용', '설정·주의점'],
     'rows': [['Shared motion V82',
               'YOLO 선택 층과 Motion MLP',
               '2 epoch, AdamW, motion lr0.001 / YOLO lr0.00001, loss=Ldet+Lmotion'],
              ['Re-linking V95 계열',
               'Candidate / no-match',
               'Query CE + 0.25 pair BCE, hard-negative 가중, unknown label은 supervision에서 제외'],
              ['Continuity/source V129',
               '위험도와 rivalry / prior 보존',
               '30 epoch budget, AdamW lr0.001, weight decay0.0001, clip5; 개발 fold loss로 checkpoint 선택'],
              ['Person V137 frozen-person',
               'Continuity를 고정하고 person만 학습',
               '고정 60 update, AdamW lr0.001, weight decay0.0001, clip5; 새로운 validation 선택 없음'],
              ['Guard V138', '학습 점수에 no-match 보존 규칙 적용', '추가 학습과 새 threshold 탐색 없음'],
              ['최종 Kaggle 및 classifier 제거', '동결된 모델의 비교·최적화', '새 학습 없음; 정확한 출력 일치와 네 paired repeat']]}),
   ('p',
    '재연결 학습에는 올바른 후보를 고르는 것과 아무 후보도 고르지 않는 것을 함께 넣었다. 여러 positive 후보가 있으면 그 후보들의 확률 질량을 합쳐 query loss를 계산한다. Pair BCE에는 정답을 '
    '확인한 label을 사용하고 hard negative에 더 큰 가중치를 준다. 정답이 불확실한 예제는 무조건 negative로 넣지 않았다.'),
   ('eq', 'Lrelink = Lquery + 0.25 Lpair'),
   ('p',
    'Continuity 학습에는 candidate/source BCE, query loss, 경쟁 후보 간 ranking과 확인된 prior match를 보존하는 항을 사용했다. 기본식은 L = BCE + 0.5 '
    'Lsource + 0.5 Lquery + 0.5 Lrank + 0.02 Lpositive + 0.5 Lkeep이다. 마지막 person 학습에서는 continuity와 base/no-match를 고정하고 자연 '
    '예제와 identity probe의 BCE를 평균했다. 손실이 줄어드는지와 실제 ID 연결이 바뀌는지를 각각 확인했다.'),
   ('p',
    '후단 head는 장면별 fold를 나누어 해당 영상 전체를 fitting 예제에서 제외했다. 다만 detector와 motion, 이전 규칙을 개발하는 동안 같은 장면을 여러 번 보았다. 따라서 head의 '
    'fold가 나뉘어 있어도 최종 시스템 전체의 결과는 개발 데이터 결과로 제시한다.'),
   ('p',
    '최종 세 seed는 같은 detector/motion checkpoint 위에서 후단 head가 달라지는 조건이다. Detector부터 전체 모델을 세 번 독립 학습한 결과는 아니다. DanceTrack '
    '0016과 0020은 새 tuning에 사용하지 않았고, 이 보고서의 최종 결과는 MOT17 세 개발 장면의 통제 비교로 한정했다.'),
   ('p',
    '모듈을 구현한 뒤에는 알려진 입력으로 IoU, assignment와 Kalman 계산을 확인했다. 낮은 점수에서 birth가 생기지 않는지, tentative 확인과 lost 만료가 규칙대로 되는지도 검사했다. '
    '최종 구현 최적화에서는 검출 순서, embedding, 출력 파일 hash와 전체 시퀀스 지표를 대조하여 계산을 바꾸지 않았는지 확인했다.')]),
 ('8. 최종 평가 설계',
  [('table',
    {'caption': '표 4. 최종 정확도 비교의 데이터와 조건',
     'headers': ['항목', '조건'],
     'rows': [['개발 장면', 'MOT17-04-FRCNN 1,050프레임(30fps), 05 837프레임(14fps), 11 900프레임(30fps)'],
              ['전체 수', '2,787프레임, 전처리된 eligible GT 관측 63,910개'],
              ['검출 / 외형',
               '공유 frozen YOLO, 640 letterbox, NMS conf0.1 / IoU0.7 / person / max1000; OSNet FP32, batch64 및 원래 tail'],
              ['공식 추적기', '고정 공개 commit, track_thresh0.6, track_buffer30, match_thresh0.9, mot20=False, 원 FPS-scaled buffer'],
              ['학습·튜닝', '최종 비교 중 없음. 기존 개발 장면이므로 independent test로 명명하지 않음'],
              ['Seed', '20261201/2/3 전체 보고; 대표 seed20261203을 사전 지정'],
              ['자원 반복', '동일 한 T4에서 A→B / B→A / B→A / A→B, 독립 프로세스 8개']]}),
   ('p',
    '두 추적기가 매 프레임 새로 계산한 YOLO 박스·점수·순서가 같은지 확인한 뒤 정확도를 비교했다. 실행 시간을 잴 때도 YOLO를 실제로 실행했다. 고정 검출 캐시는 일치 여부를 검사하는 데만 사용했으며, 검출 '
    '계산을 생략한 시간을 전체 실행 시간으로 보고하지 않았다.'),
   ('eq', 'IDF1 = 2 IDTP / (2 IDTP + IDFP + IDFN)'),
   ('p',
    'IDF1은 전체 시퀀스에서 예측 ID와 정답 인물의 대응을 평가하고, IDSW는 추적 중 ID가 바뀐 사건을 센다. HOTA는 검출과 연관 품질을 함께 평가한다[8,9]. 따라서 IDF1/HOTA가 높아져도 '
    'IDSW나 Frag가 함께 줄어드는 것은 아니다.'),
   ('p',
    'GT 위치와의 비교에서는 출력 박스 중심 오차와 매칭 전 예측 중심 오차를 구분했다. 예측 오차는 source 관측이 GT와 연결되고 target에도 같은 평가 대상 GT가 있을 때 계산했으며, target '
    '검출이나 매칭 성공은 필수로 요구하지 않았다. 공통 GT/frame과 source frame까지 같은 집합을 따로 비교했다. 중복 예측은 정답에 가까운 것을 고르지 않고 source gap과 raw ID 순서로 '
    '정했다.')]),
 ('9. 공식 ByteTrack과의 정확도 비교',
  [('table',
    {'caption': '표 5. 동일 YOLO 검출 조건의 합산 정확도. 대표 seed20261203, 본 프로젝트 실측',
     'headers': ['지표', '공식 ByteTrack', 'Combined V138', '변화'],
     'rows': [['FN ↓', '28,557', '24,519', '−4,038 (−14.14%)'],
              ['FP ↓', '2,579', '4,299', '+1,720'],
              ['IDSW ↓', '127', '132', '+5'],
              ['Frag ↓', '299', '496', '+197'],
              ['IDF1 ↑', '59.164', '64.914', '+5.750점'],
              ['HOTA ↑', '46.999', '52.066', '+5.067점']]}),
   ('fig',
    {'name': 'accuracy.png', 'caption': '그림 3. 대표 seed의 IDF1/HOTA 비교. 공식 추적기에 비해 높지만, 표 5의 FP·IDSW·Frag 증가도 함께 해석해야 한다.'}),
   ('table',
    {'caption': '표 6. Combined의 세 seed와 장면별 차이',
     'headers': ['구분', 'IDF1', 'HOTA', 'IDSW'],
     'rows': [['Seed20261201', '65.877', '52.631', '128'],
              ['Seed20261202', '65.493', '52.408', '131'],
              ['Seed20261203 (primary)', '64.914', '52.066', '132'],
              ['공식 ByteTrack', '59.164', '46.999', '127']]}),
   ('sub', '9.1. 추적 품질 개선의 실제 의미'),
   ('p',
    '여기서 추적 품질이 좋아졌다는 것은 더 많은 정답 관측을 출력에 유지하고, 전체 시퀀스의 IDF1과 HOTA가 높아졌다는 뜻이다. GT 관측 63,910개 중 출력 TP는 35,353개에서 39,391개로 '
    '늘었다. 차이인 4,038개는 서로 다른 사람 수가 아니라 사람-프레임 관측 수다. 같은 사람이 여러 프레임에 나타나면 각각 센다. 두 추적기에 같은 검출을 넣었으므로, 이 FN 감소는 YOLO 검출기가 더 '
    '좋아졌다는 뜻은 아니다.'),
   ('p',
    'IDF1은 5.750점, HOTA는 5.067점 높아졌지만 IDSW는 127개에서 132개로 늘었다. 더 많은 관측을 유지하는 이득과 일부 ID 연결 오류가 동시에 나타난 결과다. Frag도 299개에서 '
    '496개로 늘었으므로 모든 사람을 더 오래 끊김 없이 추적했다고 설명할 수는 없다. 개선은 관측 coverage와 전체 평가 점수에서 확인되었고, ID 변경과 끊김은 남은 문제이다. 이 비교만으로 각 모듈의 '
    '기여를 따로 나눌 수는 없다.'),
   ('p',
    '세 seed 모두 공식 추적기보다 IDF1/HOTA가 높았고 IDSW는 많았다. IDF1 평균±표본 표준편차는 65.428±0.485, HOTA는 52.369±0.285였다. 이는 공유 '
    'detector/motion 조건에서 후단 seed에 따른 변화를 정리한 값이다.'),
   ('p',
    '장면별로 보면 IDSW는 04에서 65→74, 05에서 46→41, 11에서 16→17이었다. 05에서는 5개 줄었지만 다른 두 장면의 증가가 더 커서 합계는 5개 늘었다. FN과 IDF1/HOTA는 세 장면 '
    '모두 개선되었고 FP와 Frag는 모두 증가했다. 처음 목표였던 ID switch 감소는 장면별로 달랐으며, 전체 합계에서는 달성하지 못했다.')]),
 ('10. GT 위치 오차와 해석 범위',
  [('table',
    {'caption': '표 7. 공통 GT/frame 및 공통 source 조건에서의 중심 오차, 대표 seed',
     'headers': ['비교 subset', '표본 수', '공식 평균 L2', 'Combined 평균 L2'],
     'rows': [['출력 공통 target', '34,460', '9.748 px', '9.706 px'],
              ['Prior 공통 target', '35,552', '11.182 px', '10.883 px'],
              ['Prior 공통 target + source', '34,967', '10.900 px', '10.740 px']]}),
   ('p',
    '같은 target과 source를 비교한 예측 중심 RMSE는 17.026→16.762 px, 이미지 대각선 대비 평균 오차는 0.6243%→0.6137%였다. 평균 pixel 오차의 감소율은 약 1.47%였다. '
    '감소 폭이 작고 현재 영상 특징도 사용하는 시스템 간 비교이므로, 이것만으로 Motion MLP가 Kalman보다 항상 더 정확하다고 판단하지 않았다.'),
   ('p',
    '공통 source 예측 34,967개 중 34,397개는 직전 관측으로부터의 자체 Kalman 예측이었다. Visual motion이 작동한 공통 집합 중 관측 간격 2–4의 181개에서는 평균 오차가 '
    '20.697→18.569 px, 5–15 bin의 40개에서는 25.333→20.918 px였다. 이 작은 집합에는 서로 다른 tracking state가 선택된 조건도 포함되므로, 장시간 가림 전체의 회복 '
    '성능을 대표한다고 보기는 어렵다.'),
   ('p',
    '위치 오차와 함께 coverage를 확인한 이유는 어려운 대상을 적게 출력하면 오차 평균만 좋아질 수 있기 때문이다. 공식 TP coverage는 55.317%, Combined는 61.635%였다. 각 시스템이 '
    '성공한 서로 다른 관측 전체에서 계산하면 출력 평균 오차는 10.005→10.165 px가 된다. 공통 집합의 비교와 전체 출력 집합의 비교를 구분해 해석했다.'),
   ('p',
    '또한 관측 gap을 그대로 가림 시간이라고 부르지 않았다. Gap에는 실제 가림 외에도 detector 미검출, 화면 밖 이동과 matching 실패가 섞일 수 있다. 가림 길이에 따른 성능을 확인하려면 이 '
    '원인을 구분한 별도 평가가 필요하다.')]),
 ('11. 시간 및 공간 비용 비교',
  [('table',
    {'caption': '표 8. 공식 추적기 비교 세션의 자원 비용. 네 반복의 평균',
     'headers': ['항목', '공식 ByteTrack', 'Combined V138'],
     'rows': [['Full pipeline', '29.540 ms/frame', '122.641 ms/frame'],
              ['Effective FPS', '33.85', '8.15'],
              ['Peak allocated GPU', '35.691 MiB', '288.556 MiB'],
              ['Peak reserved GPU', '58.000 MiB', '354.000 MiB'],
              ['Sampled max CPU RSS', '1,425.331 MiB', '1,740.983 MiB']]}),
   ('fig',
    {'name': 'costs.png', 'caption': '그림 4. 같은 T4 세션에서 측정한 전체 pipeline 및 GPU/CPU 메모리. 각 비용이 커진 사실을 정확도 개선과 별도로 보고한다.'}),
   ('p',
    '정확도 개선의 비용도 컸다. Combined는 네 paired repeat 모두 공식 추적기보다 느렸고 전체 시간은 평균 약 4.15배였다. OSNet appearance 단계가 71.05 ms/frame으로 '
    '전체의 57.9%를 차지했다. Tracker update만의 23.40 ms에는 외형 추출이 빠져 있으므로 이를 전체 속도로 사용하지 않았다. 공식 조건에는 필요 없는 V138 모듈을 GPU에 올리지 않았다.'),
   ('p',
    '시간에는 이미지 읽기, 전처리, 전송, 실제 YOLO/NMS 실행과 필요한 모듈·worker 대기를 포함했다. 두 조건 모두 frame마다 같은 CUDA synchronization을 적용했다. 모델 로딩, 출력 '
    '저장, hash 기록과 GT 평가는 시간 밖에 두었다. 각 장면 첫 10프레임은 latency 집계에서만 제외하고 정확도와 GPU peak에는 포함했다.'),
   ('p',
    'GPU 메모리는 PyTorch의 allocated와 reserved를 나누어 기록했다. CPU RAM은 샘플링한 RSS이며 실제 순간 최대값과 같다고 보장하지 않는다. 추적 상태 메모리에는 제한된 history뿐 '
    '아니라 남아 있는 ID alias도 포함했다. 서로 다른 메모리 지표를 합쳐 하나의 절감량으로 계산하지 않았다.'),
   ('p',
    '계산량을 단순화하면 고정 차원 Kalman 예측은 트랙 수 T에 대해 O(T), 후보 행렬은 O(TD), 정사각 dense Hungarian 할당은 n=max(T,D)에 대해 O(n³)로 설명할 수 있다. '
    'Combined에는 검출 crop 수에 따른 OSNet, MLP scoring과 ID 재연결이 추가된다. 실제 속도는 후보 수, 구현과 장비의 영향을 받으므로 이론식과 T4 실측값을 함께 제시했다.')]),
 ('12. 출력 보존 classifier 제거 실험',
  [('p',
    '실행 비용을 줄이기 위해 OSNet의 평가 경로도 확인했다. 평가 모드에서는 512차원 embedding을 반환한 뒤 종료해 classifier를 호출하지 않는다[7]. 그러나 checkpoint에는 '
    '4,101×512 weight와 4,101 bias, 총 8,415,252 byte(8.025410 MiB)의 FP32 파라미터가 남아 있었다. CPU에서 checkpoint를 엄격히 읽은 뒤 이 module만 '
    'Identity로 교체하고 GPU로 옮겼다.'),
   ('table',
    {'caption': '표 9. 별도 동일-T4 세션에서 Combined와 classifier 제거만 비교',
     'headers': ['항목', '원래 Combined', 'Classifier 제거', '변화'],
     'rows': [['Full pipeline', '123.274 ms', '123.141 ms', '−0.108%'],
              ['Peak allocated GPU', '275.446 MiB', '268.779 MiB', '−6.667 MiB'],
              ['Peak reserved GPU', '354.000 MiB', '338.000 MiB', '−16.000 MiB'],
              ['Sampled max CPU RSS', '1,742.700 MiB', '1,761.787 MiB', '+19.087 MiB']]}),
   ('fig',
    {'name': 'classifier.png', 'caption': '그림 5. Classifier 제거 ablation의 같은 세션 결과. 두 GPU 지표는 서로 중복되는 측정이므로 절감량을 더하지 않는다.'}),
   ('p',
    '변경 전후 2,787프레임과 세 seed, 총 8,361개 frame/seed 쌍을 비교했다. 입력 batch와 순서, 원본·정규화 embedding, 최종 출력 및 확인한 Kalman/alias 상태가 같았다. '
    'Classifier 호출은 0회, active weight hash도 동일했다. 네 반복 모두 allocated GPU 메모리가 6.667 MiB, reserved가 16 MiB 줄었다.'),
   ('p',
    '시간은 두 반복에서 빨라지고 두 반복에서 느려졌다. 변화율은 +0.568%, +0.228%, −0.316%, −0.906%였고 평균은 −0.108%였다. CPU RSS는 평균 19.09 MiB 증가했다. 이미 '
    '계산에 쓰지 않던 층을 제거한 것이므로, 이 실험의 성과는 속도보다 출력 보존과 GPU 메모리 절감에 있다.'),
   ('p',
    '이 결과는 표 8과 다른 T4 세션에서 측정했다. 감소율은 표 9의 baseline 275.446 MiB를 기준으로 계산했다. 서로 다른 세션의 값을 섞지 않았으며, precision이나 batch를 바꾸는 '
    '실험도 포함하지 않았다. 이런 변경은 부동소수점 결과를 바꿀 수 있어[12] 별도의 정확도 검사가 필요하기 때문이다.')]),
 ('13. 실험 중 어려움과 해결 과정',
  [('sub', '13.1. 검출 실패와 연결 실패를 구분하기'),
   ('p',
    '처음에는 FN이 많으면 낮은 점수 박스를 더 쓰면 될 것으로 생각했다. 하지만 사람 위치에 쓸 만한 검출이 없는 경우와, 박스가 있어도 gate·확인·생명주기에서 출력하지 못하는 경우는 해결 방법이 달랐다. '
    '이후에는 threshold만 조정하기보다 관측이 어느 단계에서 사라졌는지 추적했다. Gate 밖의 후보는 점수를 잘 학습해도 기본 matching에 사용할 수 없다는 점도 확인했다.'),
   ('sub', '13.2. 외형이 비슷한 것과 올바른 ID를 주는 것'),
   ('p',
    'Appearance memory를 추가해도 ID 오류가 사라지지는 않았다. 외형 점수가 높더라도 이전 ID가 다른 track에 사용 중이면 연결해서는 안 된다. 이 때문에 person identity와 '
    'prior-ID continuity를 나누고 source 이력과 경쟁 후보를 함께 입력했다. 비슷한 외형이나 겹친 crop은 가능한 원인이지만, 모든 memory 실패가 이 때문이라고 확인한 것은 아니다.'),
   ('sub', '13.3. ID가 처음 잘못 연결된 지점 찾기'),
   ('fig',
    {'name': 'failure.png',
     'caption': '그림 6. Scene05 seed2 학습 prefix에서 확인한 source-ID 선점 사례. 개별 frame/ID를 차단한 실험은 원인 진단용이며 실제 배포 규칙에 넣지 않았다.'}),
   ('p',
    '구체적인 ID 오류는 V137의 Scene05 seed2 학습 구간에서 추적했다. Frame 283의 new64→old57은 person 보정 전 advantage −0.064810이 보정 후 '
    '+0.036920으로 바뀌어 허용되었다. 그 결과 old57이 먼저 사용되어 frame 286의 new67은 그 ID를 선택할 수 없었고 old61로 연결되면서 GT26에 ID switch가 추가되었다. 마지막에 '
    '잘못 보이는 match보다, 그보다 앞선 ID 선점이 원인이었다.'),
   ('p',
    'Frame 283의 연결만 끄면 reference 결과로 돌아왔지만, frame 286의 fallback 하나만 끄는 것으로는 switch가 사라지지 않았다. 이 진단을 바탕으로 person 보정이 기존 '
    'no-match를 뒤집지 못하게 하는 V138 guard를 만들었다. 특정 frame 번호나 ID를 실제 규칙에 넣지는 않았다. Frame 283 pair의 학습 label은 unknown으로 유지했다. 나중에 '
    '오류가 생겼다는 이유만으로 그 pair를 wrong-person 정답으로 바꾸지 않았다.'),
   ('p',
    '학습을 늘리는 실험도 항상 도움이 되지는 않았다. 일부 continuity 재학습에서는 fitting margin이 좋아졌지만 비교 영상의 출력은 그대로였고, 필요한 재연결까지 거절하는 경우도 있었다. 그래서 '
    'checkpoint는 loss만으로 판단하지 않고 FN, IDSW와 IDF1을 함께 비교했다. 최종 구성에는 확인된 회귀를 막는 guard를 남겼지만, 공식 추적기보다 IDSW가 5개 많다는 한계도 그대로 '
    '남았다.'),
   ('table',
    {'caption': '표 10. 피드백 항목과 확인한 증거',
     'headers': ['피드백', '수행한 내용', '남은 한계'],
     'rows': [['모듈 직접 구현·역할 검증', '자체 KF/IoU/할당/생명주기, 함수·reference 대조', '구현 내용과 기존 알고리즘, 보조 도구의 역할을 구분'],
              ['역전파 신경망 활용', '공유 P3 Motion MLP와 ID 관련 head, gradient audit', '최종 metric까지 end-to-end 미분하지 않음'],
              ['위치와 GT 비교', '공통 target/source prior, 오차와 coverage', '현재 특징을 보는 보정, 독립 MLP 효과 아님'],
              ['공식 모델과 비용 비교', '동일 검출, 단일 T4, 네 paired repeat', '학습·pipeline 구조 차이를 모두 인과 분해하지 못함'],
              ['가림 뒤 ID 유지', '잘못된 source 선점·no-match·eligibility 분석', '일반화된 occlusion-duration 실험과 독립 검증은 부족']]})]),
 ('14. 결론과 앞으로의 연구',
  [('sub', '14.1. 출발점에서 최종 구성까지'),
   ('p',
    '처음에는 ByteTrack의 낮은 점수 박스가 가림 뒤 ID 유지에 어떤 도움을 주는지 확인하는 것이 목표였다. 학기 말에는 자체 Kalman·할당·생명주기에 공유 특징 Motion MLP, 외형 이력과 학습 '
    '기반 ID 재연결을 결합하고, 공식 추적기와 정확도·위치·실행 비용을 같은 조건에서 비교하는 단계까지 진행했다. 공개 코드를 실행하는 데서 시작해 각 모듈의 입력과 결과를 설명하고 검증하는 과정으로 발전했다.'),
   ('p',
    '최종 개발 장면 비교에서는 FN이 14.14% 줄고 IDF1이 5.750점, HOTA가 5.067점 높아졌다. 반면 IDSW는 127→132, Frag는 299→496으로 늘었고 전체 시간도 '
    '29.540→122.641 ms/frame으로 증가했다. 따라서 이번 결과는 더 많은 관측과 높은 전체 점수를 얻는 대신 일부 ID 오류와 비용이 늘어난 구성으로 정리한다. 처음 원했던 전체 ID switch '
    '감소는 아직 남은 과제다.'),
   ('p',
    'Classifier 제거는 정확도를 높이는 학습 결과와 구분했다. 테스트한 출력은 같았고 GPU 메모리는 줄었지만, 실질적인 속도 개선은 확인하지 못했다. 반복 사용한 개발 장면, 공유 checkpoint, 작은 '
    '일부 recovery 집합과 학습·추론 입력 차이도 일반화를 판단할 때 고려해야 한다.'),
   ('sub', '14.2. 다음 연구에서 먼저 확인할 것'),
   ('p',
    '다음에는 사용하지 않은 정답 label이 있는 장면을 먼저 정하고, 현재 가중치와 기준값을 고정한 상태로 평가하려 한다. 그 결과를 보고 같은 장면에서 다시 기준을 고르지는 않을 것이다. FN, FP, IDSW, '
    'Frag, IDF1/HOTA와 위치 오차를 함께 기록하고, 실제 가림과 단순 미검출을 구분해 관측 간격별로 분석할 계획이다.'),
   ('p',
    '모델을 더 크게 만들기 전에, 남은 ID 오류를 검출 부재, gate 탈락, 후보 만료, ID 경쟁과 오선택으로 나누어 보려 한다. 학습 장면에서 확인한 correct re-link와 hard negative를 '
    '모으고, 바꾼 모듈 하나의 효과를 비교할 것이다. 특히 Kalman-only와 Motion MLP 보정 조건의 lifecycle·출력 규칙을 맞춘 비교가 필요하다. 이를 통해 전체 모델의 개선과 motion 보정 '
    '자체의 기여를 구분할 수 있다.'),
   ('sub', '14.3. 실제 환경으로 확장할 때'),
   ('point', '소규모 현장 검증: 촬영과 보관이 허용된 캠퍼스 보행 통로의 단일 카메라 영상부터 시작한다. 조명, 카메라 움직임과 사람 밀도를 달리해 같은 ID를 유지하는지 확인한다.'),
   ('point',
    '가림 이후 재연결 평가: 실제 가림과 단순 미검출을 구분하고, 가림 길이별 이전 ID 회복률과 IDSW·Frag를 함께 측정한다. 긴 가림에서 다른 사람에게 ID가 넘어가는 사례를 우선 분석한다.'),
   ('point', '새 환경에서의 일반화 확인: 미사용 labeled 영상에서 가중치와 threshold를 고정해 평가한다. 현장에 맞춘 추가 학습이 필요하면 학습·검증·최종 평가 영상을 먼저 분리한다.'),
   ('point',
    '실시간 처리 비용 개선: 30fps의 프레임당 처리 예산은 약 33.3 ms이며 현재 Combined는 122.641 ms이다. CPU crop, 데이터 전송과 OSNet 추론을 나누어 측정하고, 제한된 '
    'buffer와 작업 병렬화로 병목을 줄인다.'),
   ('point',
    '외형 메모리의 안전한 관리: 겹침이나 낮은 검출 신뢰도로 불확실한 외형이 저장되는지 확인한다. 저장 품질과 기록 수를 조절할 때 ID 회복률뿐 아니라 잘못된 재연결과 메모리 사용량을 함께 비교한다.'),
   ('point',
    '실제 사용 가능성 판단: FN·FP·IDSW·Frag·IDF1/HOTA와 지연 시간·메모리를 함께 보고한다. 경량화로 속도가 빨라져도 정확도가 떨어지는지 확인하고, 이번 실험만으로 현장 안정성을 주장하지 '
    '않는다.'),
   ('p',
    '이번 프로젝트에서 얻은 가장 중요한 배움은 위치가 가까운 박스, 같은 사람처럼 보이는 박스, 올바른 이전 ID를 가진 박스가 반드시 같지는 않다는 점이다. 앞으로도 점수가 올랐다는 결과에서 멈추지 않고, 어떤 '
    '관측을 더 유지했고 어떤 연결을 잘못했는지 코드와 실제 frame으로 설명하는 방향으로 연구를 이어가고 싶다.')]),
 ('부록 A. 코드와 재현 자료',
  [('p',
    '프로젝트 코드와 실험 자료는 아래 GitHub 저장소의 final_2026 폴더에 공개했다. portable_assets/code에는 최종 추론 모듈, experiments에는 비교·최적화 코드, '
    'notebooks에는 Kaggle 실행 절차, verified_results에는 확인한 표와 프로토콜을 정리했다. SOURCE_MAP.md에서 보고서의 모듈 설명과 주요 파일을 함께 볼 수 있다.'),
   ('table',
    {'caption': '표 A1. 보고서 설명과 파일의 대응',
     'headers': ['설명', '주요 파일'],
     'rows': [['KF / IoU / 할당', 'portable_assets/code/kalman.py, assignment.py'],
              ['단계별 matching / lifecycle', 'portable_assets/code/tracker84.py, size_tracker.py'],
              ['공유 P3 motion / 학습',
               'model82.py, shared_model.py; historical_workspace/.../shared_feature_joint_v82/train82.py'],
              ['Candidate / no-match / alias', 'model95.py, features95.py, decoder96.py'],
              ['Continuity / person / guard', 'model129.py, model135.py, model137.py, run_colab.py'],
              ['Classifier 제거 / 동등성', 'experiments/kaggle_osnet_classifier_v159/classifier_variant.py, classifier_proof.py'],
              ['실행 절차', 'notebooks/V138_vs_Official_ByteTrack_Kaggle_T4.ipynb 및 V138_OSNet_NoClassifier_Kaggle_T4.ipynb']]}),
   ('p',
    '실행에는 원 실험의 V138_T4_Assets.zip과 V138_T4_Images.zip 또는 같은 hash의 파일이 필요하다. 전체 MOT 이미지·GT와 학습 가중치는 이 소스 추가 폴더에 포함하지 않았으며, '
    '필요한 경로와 checksum은 manifest와 FILES_SHA256에 기록했다. 데이터셋 URL은 참고문헌 [11]에 제시했다.'),
   ('p',
    '과거 학습·분석 코드는 historical_workspace에 보관했다. 일부 단계는 당시의 cache와 workspace 경로를 사용하므로 모든 실험을 현재 노트북 하나로 처음부터 재학습할 수 있는 형태는 '
    '아니다. 최종 동결 모델의 실행은 portable Kaggle notebook을 기준으로 하며, 미완성 과거 snapshot은 archive note로 구분했다.'),
   ('p',
    'Kaggle notebook에 기존 assets dataset을 연결하고 한 T4만 사용하도록 설정한 뒤 순서대로 실행한다. 원 파일 2,914개를 검증하고 추론 출력을 고정한 다음 GT 평가를 수행한다. 결과 '
    'ZIP에는 실행 순서, 환경, source/model/input/output hash와 반복별 시간·메모리 기록을 남겼다.'),
   ('p',
    '사용한 논문, 공개 코드, 사전학습 모델과 평가 도구는 참고문헌과 THIRD_PARTY 문서에 출처를 기록했다. 코드 정리와 문서 검토에는 생성형 AI를 보조 도구로 사용했으며, 보고서의 수치는 실행 로그와 평가 '
    '파일로 확인했다.')])]
