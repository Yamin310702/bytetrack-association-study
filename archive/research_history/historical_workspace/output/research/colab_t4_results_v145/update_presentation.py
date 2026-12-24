from pathlib import Path
import json,csv
R=Path(__file__).resolve().parents[3];D=R/'output/v138_canva_final';H=Path(__file__).resolve().parent
summary=json.loads((H/'verified/summary.json').read_text());p=summary['primary'];b=summary['official']
case=json.loads((D/'case.json').read_text())
for f in case['frames']:
 for method in ['Official_ByteTrack','V138_s20261203']:
  old=case['data'][str(f)]['predictions'][method]
  file=H/'received/repeat_1/fresh/cuda'/method/'tracking/full/MOT17/trackers'/method/'data'/f'{case["scene"]}.txt'
  rows=list(csv.reader(file.open()));row=next(r for r in rows if int(float(r[0]))==f and int(float(r[1]))==old['id']);old['box']=list(map(float,row[2:6]))
case['note']='T4 fresh repeat1 output; GT66; own ID4 to44, official ID2 stable. Same event as CPU reference; no isolated causal claim.'
(D/'case_t4.json').write_text(json.dumps(case,indent=2))
s=(D/'design.mjs').read_text()
s=s.replace("['cost','추가 모듈만큼 시간과 저장 공간도 늘었습니다',35]","['cost','T4에서 실행 시간과 GPU 메모리를 측정했습니다',35]")
ko8='T4 GPU에서 전체 파이프라인을 두 번 반복 측정했습니다. 공식 ByteTrack은 프레임당 약 31밀리초, 제 모델은 약 147밀리초였습니다. GPU 메모리 최대 할당량도 약 74에서 279 MiB로 커졌습니다. 외형 추출 단계가 전체 시간의 약 65퍼센트를 차지했습니다. 추가 모듈의 효과와 함께 실행 비용도 확인했습니다.'
mm8='T4 GPU ပေါ်မှာ full pipeline ကို နှစ်ကြိမ်စမ်းထားပါတယ်။ Official ByteTrack က frame တစ်ခုကို 31 ms ခန့်၊ ကျွန်မ model က 147 ms ခန့် ကြာပါတယ်။ GPU peak allocated memory ကလည်း 74 MiB ခန့်ကနေ 279 MiB ခန့် ဖြစ်လာပါတယ်။ Appearance extraction အဆင့်က စုစုပေါင်းအချိန်ရဲ့ 65% ခန့် ယူပါတယ်။ ဒါကြောင့် module ထပ်ထည့်ထားတဲ့ အကျိုးနဲ့အတူ execution cost ကိုပါ စစ်ထားပါတယ်။'
oldko='CPU 한 thread에서 추적 시간은 약 0.77에서 5.61밀리초로 늘었습니다. 저장한 온라인 상태도 약 0.79에서 178.63 MiB로 커졌습니다. 이 수치는 전체 프로세스 최대 메모리는 아닙니다. 외형 추출과 이력을 관리하는 비용이 있어서, 정확도뿐 아니라 계산량도 함께 보고했습니다.'
oldmm='CPU thread တစ်ခုမှာ tracking အချိန်က 0.77 ms ကနေ 5.61 ms ဖြစ်လာပါတယ်။ သိမ်းထားတဲ့ online state ကလည်း 0.79 MiB ကနေ 178.63 MiB ဖြစ်လာပါတယ်။ ဒီ memory က process တစ်ခုလုံးရဲ့ peak မဟုတ်ပါဘူး။ Appearance နဲ့ history ထိန်းတဲ့ cost ရှိလို့ accuracy အပြင် computation နဲ့ memory ကိုပါ report လုပ်ပါတယ်။'
assert oldko in s and oldmm in s;s=s.replace(oldko,ko8).replace(oldmm,mm8)
s=s.replace('T4 결과는 아직 확정하지 않아 이 발표의 검증 수치에 넣지 않았습니다.','T4에서 두 번 실행해 기존 정확도 지표를 재현했습니다. Colab CPU 대조 실험은 하지 않아 CPU 대비 속도 향상은 주장하지 않았습니다.')
s=s.replace('T4 result မပြီးသေးလို့ verified result အဖြစ် မထည့်ပါဘူး။','T4 ပေါ်မှာ နှစ်ကြိမ်စမ်းပြီး အရင် accuracy metrics ကို ပြန်ရပါတယ်။ Colab CPU control မလုပ်ထားလို့ CPU ထက် ဘယ်နှဆမြန်တယ်လို့ မဆိုပါဘူး။')
s=s.replace('T4 run not completed and not claimed.','T4 fresh inference completed, two repeats. No Colab CPU control. Position EPE remains from the earlier CPU experiment.')
s=s.replace("DIR+'/case.json'","DIR+'/case_t4.json'")
a=s.index("  } else if(kind==='cost'){");z=s.index("  } else if(kind==='closing'){",a)
new="""  } else if(kind==='cost'){
+   t(s,'Tesla T4, fresh YOLO / OSNet, 2회 평균',60,128,1120,38,17,C.muted);
+   nativeChart(s,'실측 전체 파이프라인, ms/frame',[30.862036190968446,146.78287195085238],60,205,535,345,180,'0.00');nativeChart(s,'CUDA peak allocated, MiB',[73.82861328125,278.66162109375],675,205,535,345,350,'0.00');
+   t(s,'외형 처리: 95.7 ms, 전체의 65%\\nColab CPU 대조 실험 없음',60,585,535,80,18,C.teal,true);t(s,'PyTorch 최대 할당량\\n모델과 GPU tensor 포함',675,585,535,80,18,C.muted);
+   note(s,n,[ROOT+'/output/research/colab_t4_results_v145/REPORT.md',ROOT+'/output/research/colab_t4_results_v145/verified/runtime_repeat_means.csv']);
""".replace('\n+','\n')
s=s[:a]+new+s[z:]
s=s.replace("[['공통 평가 집합','공식 EPE px','V138 EPE px']","[['공통 평가 집합 (CPU)','공식 EPE px','V138 EPE px']")
s=s.replace('안전 조건 미통과 모델은 채택하지 않음\\n진행 중인 T4 실험은 확정 수치에서 제외','안전 조건 미통과 모델은 채택하지 않음\\nT4 두 번 실행, 정확도 지표 동일')
s=s.replace("DIR+'/Korean_Burmese_Script.md'","DIR+'/Korean_Burmese_Script_T4.md'")
(D/'design_t4.mjs').write_text(s)
script=json.loads((D/'Natural_Script_Korean_Burmese.json').read_text())
script[7].update(title='T4에서 실행 시간과 GPU 메모리를 측정했습니다',ko=ko8,mm=mm8)
script[11]['ko']='아래 위치 오차는 기존 CPU 실험의 결과입니다. '+script[11]['ko']
script[11]['mm']='အောက်က position error ဇယားက အရင် CPU experiment ရဲ့ ရလဒ်ပါ။ '+script[11]['mm']
script[15]['ko']=script[15]['ko'].replace('T4 결과는 아직 확정하지 않아 이 발표의 검증 수치에 넣지 않았습니다.','T4에서 두 번 실행해 기존 정확도 지표를 재현했습니다. Colab CPU 대조 실험은 하지 않아 CPU 대비 속도 향상은 주장하지 않았습니다.')
script[15]['mm']=script[15]['mm'].replace('T4 result မပြီးသေးလို့ verified result အဖြစ် မထည့်ပါဘူး။','T4 ပေါ်မှာ နှစ်ကြိမ်စမ်းပြီး အရင် accuracy metrics ကို ပြန်ရပါတယ်။ Colab CPU control မလုပ်ထားလို့ CPU ထက် ဘယ်နှဆမြန်တယ်လို့ မဆိုပါဘူး။')
(D/'Natural_Script_T4_Korean_Burmese.json').write_text(json.dumps(script,ensure_ascii=False,indent=2))
print('Prepared T4 deck and updated scripts')
