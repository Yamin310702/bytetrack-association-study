"""Learning guide and measured first ablation. No invented performance claims."""
import csv,html,json,os,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results'

def main():
 rows=list(csv.DictReader((OUT/'combined_metrics.csv').open()));checks=json.loads((OUT/'module_checks.json').read_text());plan=json.loads((OUT/'plan.json').read_text())
 os.environ['MPLCONFIGDIR']='/private/tmp/bytetrack_audit_mpl';import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 colors=['#8c9cac','#4d8dc0','#8975b5','#168b7a'];fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
 for ax,key in zip(axes.flat,['MOTA','IDF1','HOTA','IDSW','FN','FP']):
  values=[float(q[key]) for q in rows];ax.bar(range(4),values,color=colors);ax.set_xticks(range(4),['A: IoU','B: +Kalman','C: +Hungarian','D: +Low-score'],rotation=15);ax.set_title(key+(' (higher better)' if key in ['MOTA','IDF1','HOTA'] else ' (lower better)'));ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
  lo=min(0,min(values));hi=max(values);ax.set_ylim(lo-(hi-lo)*.05 if lo<0 else 0,hi+(hi-lo)*.2)
  for i,v in enumerate(values):ax.text(i,v+(hi-lo)*.02,f'{v:.2f}' if key in ['MOTA','IDF1','HOTA'] else str(int(v)),ha='center',fontsize=9)
 fig.suptitle('Own NumPy tracking modules: first controlled A-D ablation',fontsize=17,weight='bold');fig.savefig(OUT/'ablation_comparison.png',dpi=170);plt.close(fig)
 # Previously verified official reference, same archived detector/split. No rerun claim.
 sys.path.insert(0,str(HERE.parent/'neural_recovery_reid'));import reid_runtime as context
 reference=next(q for q in csv.DictReader((context.n.r.x.OUT/'combined_metrics.csv').open()) if q['variant']=='official_reference')
 reference=dict(reference);reference['MOTA']=100*(1-(int(reference['FP'])+int(reference['FN'])+int(reference['IDSW']))/(int(rows[0]['IDTP'])+int(rows[0]['IDFN'])));reference['tracker_only_FPS']='not measured here'
 tablekeys=['variant','MOTA','IDF1','HOTA','IDSW','FP','FN','Frag','tracker_only_FPS']
 def table(data):
  text='<div class="scroll"><table><tr>'+''.join('<th>'+k+'</th>' for k in tablekeys)+'</tr>'
  for q in data:
   text+='<tr>'
   for k in tablekeys:
    value=q[k]
    if k in ['MOTA','IDF1','HOTA','tracker_only_FPS']:
     try:value=f'{float(value):.3f}'
     except ValueError:pass
    text+='<td>'+html.escape(str(value))+'</td>'
   text+='</tr>'
  return text+'</table></div>'
 lines=['OPTION2: OWN MODULAR TRACKING FOUNDATION','', 'Implementation: AI-assisted educational code. Own NumPy Kalman, IoU, primal-dual Hungarian assignment, two-stage association and lifecycle. The student must study, explain and review the code; numerical equivalence tests do not prove student understanding.',
  'No detector/neural model training. No new algorithm or exact official ByteTrack reproduction claim. Detector remains existing frozen MOT YOLOX cache for this first implementation check; YOLOv8n/YOLO11n detector adapter is a later separate step.',
  'A: high-score IoU greedy, no Kalman. B: A+Kalman. C: replace greedy with own global assignment. D: C+low-score association. Same detection caches, high/low thresholds, matching gates, birth/confirmation/lifecycle and raw output geometry. Retention one second per scene FPS.',
  'State cx,cy,w,h,vx,vy,vw,vh; own filter differs from official ByteTrack xyah parameterization. Assignment uses cardinality-first then IoU, unlike official cost-limited LAP. First-frame births active, later births need a confirming high observation. High-stage confirmed/lost priority; low stage previously active confirmed tracks only; no low-score births. Predictions used for matching, no extrapolated lost outputs.',
  'Verification:810 rectangular random assignment matrices vs SciPy optimal cost;100 exhaustive gated matching checks; greedy counterexample;300 Kalman predict/update steps vs OpenCV with missing observations. Maximum state error '+str(checks['max_state_error'])+', covariance error '+str(checks['max_covariance_error'])+'. Lifecycle/confirmation/low-stage behavior checked.',
  'Scope:7 previously inspected MOT17 second-half windows,2652 frames. Retrospective development, not new unseen validation/full-scene benchmark. Same original archived detections; original detector inference not rerun.',
  'Tracking FPS excludes detector, cache reads, output writing and evaluation. Single ordered replay; not a rigorous speed comparison or end-to-end FPS. Pure Python Hungarian overhead can dominate.',
  '', 'Measured results; do not assume every added module improves every metric:']
 for q in rows+[reference]:lines.append(' | '.join(str(q[k]) for k in tablekeys))
 lines+=['','Next: work through own Kalman/assignment equations, visualize predictions against observations; add a lightweight pretrained detector adapter and cache its outputs once; rerun the frozen A-D protocol and official reference on those SAME new detections. Do not compare a YOLOv8n custom tracker against official YOLOX detections and attribute the difference to tracking.','Earlier neural experiments/failure cases remain supplementary and are not deleted.']
 (OUT/'report.txt').write_text('\n'.join(lines)+'\n')
 text='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Option 2 — Own Modular Tracker</title><style>body{font-family:Arial,"Myanmar Sangam MN",sans-serif;color:#183147;background:#edf3f7;line-height:1.9;margin:0}main{max-width:1160px;margin:30px auto;background:white;border-radius:20px;padding:32px}h1{line-height:1.5}h2{color:#147e78;margin-top:35px}.note{padding:20px;background:#edf8f4;border-left:5px solid #168b7a}.flow{padding:20px;border:1px solid #d0dce6;border-radius:12px}pre{white-space:pre-wrap;background:#f3f6f8;padding:18px;font-size:13px}code{background:#edf3f7;padding:3px}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:10px;border-bottom:1px solid #dbe4ec;text-align:left}th{background:#edf3f7}.scroll{overflow:auto}img{width:100%}a{color:#087e83}</style><main><small>25 November 2026 · Professor feedback Option2 · First implementation milestone</small><h1>Tracking modules ကို<br>ကိုယ်တိုင်ရေးပြီး တစ်ခုချင်းစစ်ခြင်း</h1><p class="note">Core trackerကို သီးခြား NumPy codeနဲ့ စတည်ဆောက်ပြီး ပထမ A–D ablationကို runထားပါတယ်။ ဒီ codeက AIအကူအညီနဲ့ ရေးထားတာဖြစ်ပါတယ်။ Codeမှန်ကြောင်း testလုပ်ခြင်းနဲ့ ကျောင်းသားကိုယ်တိုင် နားလည်ကြောင်းပြခြင်းက မတူပါ။ Moduleတစ်ခုချင်းကို ရှင်းပြနိုင်အောင် လေ့လာရပါမယ်။</p><div class="flow">Cached detections → Own Kalman prediction → Own IoU + greedy/Hungarian → Own high/low association → Own track management → Object IDs</div><h2>၁။ ဘယ်အပိုင်းကို ကိုယ်တိုင်ရေးထားသလဲ?</h2><p><code>kalman.py</code>: NumPy matrix equationsဖြင့် prediction/updateရေးထားပါတယ်။ OpenCV KalmanFilterကို မခေါ်ပါ။<br><code>assignment.py</code>: IoU၊ greedy၊ Hungarian primal-dual solverနဲ့ unmatched optionကို ရေးထားပါတယ်။ SciPy assignmentကို runtimeမှာ မခေါ်ပါ။<br><code>modular_tracker.py</code>: High/low matching၊ birth၊ confirmation၊ lost/retention၊ removalနဲ့ outputကို စီမံထားပါတယ်။</p><h2>၂။ Kalmanရဲ့တာဝန်</h2><p>“ဒီလူက နောက် frameမှာ ဘယ်နေရာရောက်မလဲ?” ကို ခန့်မှန်းပေးပါတယ်။ လူဘယ်သူနဲ့ဘယ်သူကို ချိတ်မလဲဆိုတာကို မရွေးပါ။</p><pre>State x = [cx, cy, width, height, vx, vy, vwidth, vheight]
Prediction:
  x_pred = F x
  P_pred = F P Fᵀ + Q
Observation update:
  residual = z - H x_pred
  S = H P_pred Hᵀ + R
  K = P_pred Hᵀ S⁻¹
  x = x_pred + K residual
  P = (I-KH) P_pred (I-KH)ᵀ + K R Kᵀ</pre><p>Pက state uncertainty၊ Qက motion-model noise၊ Rက measurement noise ဖြစ်ပါတယ်။ Codeမှာ S၏ inverseကို တိုက်ရိုက်မတွက်ဘဲ linear solveသုံးပါတယ်။ ဒီ baselineက width/height stateသုံးပြီး official ByteTrackရဲ့ stateနဲ့ အတိအကျမတူပါ။</p><h2>၃။ Assignmentရဲ့တာဝန်</h2><p>“Trackအဟောင်း ဘယ်ခုကို လက်ရှိ detection ဘယ်ခုနဲ့ ချိတ်မလဲ?” ကို ဆုံးဖြတ်ပါတယ်။ Kalmanသည် နေရာခန့်မှန်း၊ assignmentသည် တွဲဖက်ရွေးချယ်ခြင်း ဖြစ်ပါတယ်။</p><pre>Example IoU matrix:
          Detection1  Detection2
Track1       0.90        0.80
Track2       0.85        0.00

Greedy: Track1→Detection1; Track2 unmatched.
Global matching: Track1→Detection2, Track2→Detection1.</pre><p>ဒီ implementationက eligible matchesအရေအတွက်ကို အရင်အများဆုံးရွေးပြီးမှ summed IoUကို အများဆုံးရွေးပါတယ်။ Dummy columnsကြောင့် မချိတ်ဘဲထားနိုင်ပါတယ်။ ဒါဟာ ကိုယ်ပိုင် baselineရဲ့ cost designဖြစ်ပြီး official ByteTrack၏ LAP objectiveနဲ့ အတိအကျမတူပါ။</p><h2>၄။ Two-stage association</h2><p>ပထမ high-score boxesနဲ့ confirmed/lost tracksကို ချိတ်ပါတယ်။ ဒုတိယအဆင့်မှာ မချိတ်ရသေးသော ယခင်frameက active confirmed tracksကို low-score boxesနဲ့ ထပ်ချိတ်ပါတယ်။ Low-score boxနဲ့ trackအသစ် မဖန်တီးပါ။ Tentative tracksကို ကျန် high-score boxesနဲ့ confirmလုပ်ပြီးမှ trackအသစ်တွေ ဖန်တီးပါတယ်။</p><h2>၅။ ပထမ ablation</h2><p>A: IoU+greedy။ B: Kalmanထည့်။ C: greedyကို Hungarianနဲ့အစားထိုး။ D: low-score second stageထည့်။ Methodအားလုံးမှာ cacheတူ၊ thresholdsတူ၊ lifecycleတူ ဖြစ်ပါတယ်။</p>'''
 text+=table(rows)+'''<img src="ablation_comparison.png" alt="A-D module ablation"><p>Metricတစ်ခုကောင်းပြီး တစ်ခုကျနိုင်ပါတယ်။ Moduleထည့်တိုင်း အားလုံးပိုကောင်းရမယ်လို့ မယူဆပါ။ FPSသည် tracker-onlyဖြစ်ပြီး YOLO inferenceမပါပါ။</p><h2>၆။ Official referenceနဲ့ နှိုင်းယှဉ်ခြင်း</h2>'''+table([rows[-1],reference])+'''<p>Official rowက ယခင်က same archived detector/splitနဲ့ verified runထားသော referenceဖြစ်ပါတယ်။ ဒီနေ့ officialကို အသစ်ပြန်runထားတာ မဟုတ်ပါ။ ကိုယ်ပိုင် filter state၊ cost objectiveနဲ့ output handlingက ကွာတာကြောင့် exact replicaဟု မခေါ်ပါ။</p><h2>၇။ စစ်ဆေးပြီးသောအရာ</h2><p>Hungarian random matrices810ခုကို SciPyနဲ့ optimal costတူကြောင်း၊ gated cases100ခုကို exhaustive oracleနဲ့တူကြောင်း စစ်ထားပါတယ်။ Kalman300stepsကို OpenCVနဲ့ numerical resultsတူကြောင်း စစ်ပြီး missing observationsနဲ့ covarianceကိုပါ စစ်ထားပါတယ်။ Lifecycle expiry၊ tentative confirmation၊ low-score birthsမရှိခြင်းနဲ့ two-stage effectကိုလည်း စစ်ထားပါတယ်။</p><h2>၈။ ဒီအဆင့်ရဲ့ scopeနဲ့ နောက်တစ်ဆင့်</h2><p>လက်ရှိ ablationက ရှိပြီးသား MOT-trained YOLOX cached detectionsပေါ်မှာ moduleအလုပ်လုပ်မှု စတင်စစ်ခြင်းပါ။ YOLOv8n/YOLO11nကို အသစ်runထားခြင်း၊ detectorကို trainလုပ်ခြင်း မဟုတ်ပါ။ Datasetက ယခင်ကကြည့်ထားသော MOT17 half-validation scenes7ခု၊ frames2652ဖြစ်လို့ independent validationမဟုတ်ပါ။</p><p>နောက်တစ်ဆင့်မှာ moduleတစ်ခုချင်းကို ကျောင်းသားကိုယ်တိုင် ရှင်းပြနိုင်အောင် worked examplesနဲ့ လေ့လာပြီး lightweight pretrained detector adapterထည့်ပါမယ်။ Detectionကိုတစ်ကြိမ် cacheလုပ်ပြီး A–Dနဲ့ official trackerအားလုံးကို detectionsတူတူပေးကာ ပြန်နှိုင်းပါမယ်။ အရင် neural experimentsကို supplementary resultsအဖြစ် သိမ်းထားပါတယ်။</p><h2>ကိုယ်တိုင် runရန်</h2><pre>/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/modular_bytetrack/test_modules.py
/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/modular_bytetrack/run_ablation.py
/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/research/modular_bytetrack/make_report.py</pre><p><a href="module_checks.json">Numerical checks</a> · <a href="combined_metrics.csv">Combined metrics</a> · <a href="metrics.csv">Per-scene metrics</a> · <a href="plan.json">Protocol</a> · <a href="report.txt">Measured report</a></p></main></html>'''
 (OUT/'guide_my.html').write_text(text)
 print(OUT/'guide_my.html')
if __name__=='__main__':main()
