import json
from pathlib import Path
D=Path('output/research/intermediate2_20261207')
old=json.loads(Path('output/research/semester_final_20261207/specs.json').read_text())
order=[0,31,5,7,8,10,32,33,2,3,4,6,9,11,12,13,14,15,16,17,20,21,22,23,24,26,27,28,29,30,34]
ko=[
'안녕하세요. 야민먓아웅입니다. 이번에는 사람이 가려졌다가 다시 나타났을 때, 같은 ID를 유지하는 문제를 공부했습니다. 핵심 모듈 구현부터 신경망 학습과 실패 분석까지, 이번 학기에 진행한 내용을 말씀드리겠습니다.',
'먼저 Kalman, IoU, Hungarian과 track 관리를 직접 구현했습니다. Kalman은 위치를 예측하고, IoU와 Hungarian은 연결을 결정합니다. 구현이 맞는지 reference와 비교했고, 같은 검출로 모듈의 역할도 시험했습니다. Low-score 연결은 놓친 사람을 줄였지만 FP가 늘었습니다.',
'다음은 교수님께서 제안하신 YOLO 특징 기반 학습입니다. Visual feature 192개와 Kalman context 18개로 Motion MLP를 학습했습니다. Detection loss와 motion loss를 함께 역전파했습니다. Motion loss는 backbone, neck과 motion head를 갱신합니다. 하지만 같은 checkpoint에서 보정을 켜면 HOTA가 낮아져, 이 설정에서는 개선을 확인하지 못했습니다.',
'그래서 다음에는 어느 사람과 연결할지를 학습해 봤습니다. 고정된 YOLO와 OSNet, 그리고 자체 Kalman으로 특징을 만듭니다. 모델의 후보 점수와 no-match 점수, IoU gate를 이용해서 연결하거나 보류합니다. 이후 전체 할당과 track 관리를 거쳐 ID를 출력합니다. 이 실행은 gap 4까지 허용하며, Motion MLP 보정은 사용하지 않았습니다.',
'학습 모델은 두 개의 작은 MLP입니다. Candidate head는 입력 18개, no-match head는 입력 9개를 받습니다. Hidden layer는 ReLU이고 출력은 logit입니다. GT로 정답 후보나 no-match label을 만들고, cross entropy loss를 역전파해서 두 head를 학습했습니다. 파라미터는 1,330개입니다. 이 실험에서 YOLO와 OSNet은 고정했고, 추론할 때는 GT를 넣지 않습니다.',
'초기 연결 실험에서는 appearance와 MLP를 더하자 IDF1이 44.400에서 46.358로 올랐습니다. Appearance 기준에 비해서도 IDF1과 HOTA가 조금 더 좋아졌습니다. 다만 FP와 fragmentation은 늘었습니다. 그래서 이 결과를 모든 오류가 줄었다는 뜻으로 해석하지 않았습니다. 이 표는 같은 검출과 평가 범위 안에서 비교한 결과입니다.',
'실패 원인도 확인했습니다. 이 사례는 정답 box가 gate를 통과했지만 reward가 음수라서 거절됐습니다. 이런 오류에서 hard context 32개를 모아 다시 학습했습니다. 하지만 경쟁 후보가 함께 있는 사례는 없었고, 자료도 서로 독립적이지 않았습니다. Training loss는 줄었지만 validation은 좋아지지 않아, 원래 V31을 유지했습니다.',
'이번 학기에는 핵심 모듈을 구현하고 검증했으며, 작은 신경망도 실제로 역전파 학습했습니다. 일부 조건에서 개선을 확인했지만 일반화와 오류 사이의 trade-off는 남았습니다. 최종발표까지는 경쟁 후보와 no-match 자료를 더 다양하게 모으고, 새로운 데이터에서 확인하려고 합니다. 감사합니다.'
]
my=[
'မင်္ဂလာပါ။ ကျွန်မက Yamin Myat Aung ပါ။ လူကွယ်သွားပြီး ပြန်ပေါ်လာတဲ့အခါ ID အဟောင်းကို ဆက်ထိန်းတဲ့ပြဿနာကို လေ့လာခဲ့ပါတယ်။ ဒီ semester မှာ လုပ်ခဲ့တဲ့ core module implementation ကနေ neural network training နဲ့ failure analysis အထိ တင်ပြပါမယ်။',
'ပထမဆုံး Kalman၊ IoU၊ Hungarian နဲ့ track management ကို ကိုယ်တိုင် implement လုပ်ခဲ့ပါတယ်။ Kalman က တည်နေရာခန့်မှန်းပြီး IoU နဲ့ Hungarian က ချိတ်ဆက်မှုဆုံးဖြတ်ပါတယ်။ Implementation ကို reference နဲ့ နှိုင်းစစ်ပြီး detection အတူတူနဲ့ module effect စမ်းခဲ့ပါတယ်။ Low-score matching က လွတ်တဲ့လူ လျော့စေပေမယ့် FP တိုးပါတယ်။',
'နောက်တစ်ခုက ဆရာအကြံပြုတဲ့ YOLO feature အခြေခံ training ပါ။ Visual feature 192 ခုနဲ့ Kalman context 18 ခုသုံးပြီး Motion MLP train ပါတယ်။ Detection loss နဲ့ motion loss ကို အတူ backpropagate လုပ်ပါတယ်။ Motion loss က backbone၊ neck နဲ့ motion head ကို update ပါတယ်။ ဒါပေမယ့် checkpoint တူတူမှာ correction ဖွင့်ရင် HOTA ကျလို့ ဒီ setting မှာ improvement မတွေ့ခဲ့ပါဘူး။',
'ဒါကြောင့် နောက်တစ်ဆင့်မှာ ဘယ်လူနဲ့ချိတ်မလဲဆိုတာ သင်ယူကြည့်ခဲ့ပါတယ်။ Fixed YOLO၊ OSNet နဲ့ own Kalman ကနေ feature ထုတ်ပါတယ်။ Candidate score၊ no-match score နဲ့ IoU gate သုံးပြီး ချိတ်မလား၊ မချိတ်ဘဲထားမလား ဆုံးဖြတ်ပါတယ်။ Global assignment နဲ့ track management ပြီးနောက် ID ထုတ်ပါတယ်။ ဒီ run က gap 4 အထိခွင့်ပြုပြီး Motion MLP correction မသုံးပါဘူး။',
'Model က MLP အသေးနှစ်ခုပါ။ Candidate head က input 18 ခု၊ no-match head က input 9 ခု လက်ခံပါတယ်။ Hidden layer က ReLU ဖြစ်ပြီး output က logit ပါ။ GT ကနေ correct candidate သို့မဟုတ် no-match label လုပ်ပြီး cross entropy loss ကို backpropagate လုပ်ကာ head နှစ်ခု train ပါတယ်။ Parameter 1,330 ခုပါ။ ဒီ experiment မှာ YOLO နဲ့ OSNet fixed ဖြစ်ပြီး inference မှာ GT မထည့်ပါဘူး။',
'အစောပိုင်း association experiment မှာ appearance နဲ့ MLP ထည့်ရင် IDF1 44.400 ကနေ 46.358 တိုးပါတယ်။ Appearance တစ်ခုတည်းထက်လည်း IDF1 နဲ့ HOTA နည်းနည်းပိုကောင်းပါတယ်။ ဒါပေမယ့် FP နဲ့ fragmentation တိုးပါတယ်။ ဒါကြောင့် error အားလုံးလျော့တယ်လို့ မယူထားပါဘူး။ ဒီ table က detection နဲ့ evaluation အတိုင်းအတာတူတဲ့ comparison ပါ။',
'Failure အကြောင်းရင်းကိုလည်း စစ်ပါတယ်။ ဒီ case မှာ မှန်တဲ့ box က gate ကျော်ပေမယ့် reward အနုတ်ဖြစ်လို့ ပယ်ခံရပါတယ်။ ဒီလို error တွေကနေ hard context 32 ခုစုကာ ထပ် train ပါတယ်။ ဒါပေမယ့် မှန်တဲ့ candidate နဲ့ မှားတဲ့ candidate အတူပြိုင်တဲ့ case မပါဘဲ data တွေကလည်း သီးခြားဖြစ်ရပ်တွေ မဟုတ်ပါဘူး။ Training loss ကျပေမယ့် validation မတိုးလို့ မူလ V31 ကို ထိန်းထားပါတယ်။',
'ဒီ semester မှာ core module တွေ implement လုပ်ပြီးစစ်ခဲ့သလို neural network အသေးကိုလည်း တကယ် backpropagation နဲ့ train ခဲ့ပါတယ်။ အချို့အခြေအနေမှာ improvement ရှိပေမယ့် generalization နဲ့ error တွေကြား အပေးအယူကျန်ပါတယ်။ Final presentation မတိုင်ခင် competing-candidate နဲ့ no-match data အမျိုးအစားပိုစုံအောင်စုကာ data အသစ်မှာ စစ်ဖို့ ရည်ရွယ်ပါတယ်။ ကျေးဇူးတင်ပါတယ်။'
]
seconds=[20,35,40,45,55,40,40,25]
rows=[]
for i,src in enumerate(order):
 if i<8:
  sources=old[src]['sources'] if src<31 else ['modular_bytetrack/results/module_checks.json' if src==31 else 'moderate_hard_pilot_v46/results/report.txt']
  title=['가림 상황에서 사람의 ID 유지','핵심 추적 모듈의 직접 구현','공유 YOLO + Motion MLP','학습 기반 매칭의 전체 구조','매칭 MLP의 역전파 학습','외형 특징과 MLP의 효과','실패 사례와 추가 학습','결론과 최종발표까지의 계획'][i]
  a={'title':title,'ko':ko[i],'my':my[i],'seconds':seconds[i],'sources':sources}
 else:
  a=old[src].copy() if src<31 else {'title':'참고문헌과 구현 자료','ko':'참고한 논문과 공식 코드, 데이터와 구현 자료를 정리했습니다. 세부 실험 출처는 각 slide notes에 남겼습니다.','my':'ကိုးကားထားတဲ့ paper၊ official code၊ dataset နဲ့ implementation ကို စုထားပါတယ်။ Experiment source အသေးစိတ်ကို slide notes မှာ ထည့်ထားပါတယ်။','sources':[]}
  a['seconds']=0
 a['source_index']=src;a['slide']=i+1;a['hidden']=i>=8
 prefix='한국어 발표 (5분 / 2차 중간발표)' if i<8 else '한국어 Q&A'
 a['notes']=prefix+'\n'+a['ko']+'\n\nမြန်မာဘာသာပြန်\n'+a['my']+'\n\nSources\n'+'\n'.join(a.get('sources',[]))
 rows.append(a)
# detailed implementation evidence and the original learning framework
rows[1]['sources']=['modular_bytetrack/results/module_checks.json','modular_bytetrack/yolov8n_study/results/combined_metrics.csv']
rows[6]['sources']=['recovery_failure_audit_v43/results/report_my.html','allframe_hard_mining_v44/results/report_my.html','moderate_hard_pilot_v46/results/plan.json']
for a in [rows[1],rows[6]]:a['notes']=a['notes'].split('\n\nSources')[0]+'\n\nSources\n'+'\n'.join(a['sources'])
(D/'specs.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
(D/'order.json').write_text(json.dumps(order))
print('Main:',8,'Q&A:',len(rows)-8,'Total seconds:',sum(seconds),'Korean characters:',sum(len(k) for k in ko))
