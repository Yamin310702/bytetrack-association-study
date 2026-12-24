"""Measured recovery-gap trade-offs; no best-setting or unseen-validation claims."""
import csv,html,json,os
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
def read(name):return list(csv.DictReader((OUT/name).open()))
def main():
 rows=read('combined_metrics.csv');metrics=read('metrics.csv');outcomes=read('recovery_outcome_summary.csv');base=rows[0];deltas=[]
 for q in rows:
  deltas.append(dict(variant=q['variant'],**{k:float(q[k])-float(base[k]) for k in ['FP','FN','IDSW','Frag','IDF1','HOTA','MOTA','low_visibility_recall_pct']}))
 scene_deltas=[]
 for scene in dict.fromkeys(q['sequence'] for q in metrics):
  if scene=='COMBINED_SEQ':continue
  b=next(q for q in metrics if q['sequence']==scene and q['variant']=='gap0')
  for k in range(1,4):
   a=next(q for q in metrics if q['sequence']==scene and q['variant']==f'gap{k}');scene_deltas.append(dict(sequence=scene,variant=f'gap{k}',**{key:float(a[key])-float(b[key]) for key in ['FP','FN','IDSW','Frag','IDF1','HOTA']}))
 import sys
 sys.path.insert(0,str(HERE.parent.parent/'neural_recovery_reid'));import reid_runtime as context
 context.c.c.write(OUT/'deltas_vs_gap0.csv',deltas);context.c.c.write(OUT/'scene_deltas_vs_gap0.csv',scene_deltas)
 plot(rows,outcomes,scene_deltas)
 lines=['LOW-SCORE RECOVERY GAP SWEEP:0/1/2/3 MISSED FRAMES','',
  'RESULT: Increasing low-score recovery eligibility reduces FN in the combined data but increases FP, IDSW and Frag; all three nonzero gaps lower combined IDF1/HOTA/MOTA versus the original gap0 baseline. Keep gap0 as the current reference; this inspected development set does not establish a universal optimal gap.',
  '', 'EXACT INTERVENTION',
  'Buffer retained at max_missed=sequenceFPS, nominal one second. High-score matching and active previous-frame low matching unchanged. Additional recovery considers only confirmed lost tracks that remain unmatched and low boxes left AFTER active tracks. k=frame-last_seen-1, allowed1..k. Thus gap0 is original D, gap1 allows one intervening missed observation, gap2 two, gap3 three.',
  'This changes low-score matching eligibility, not YOLO inference interval. Detections from every frame remain identical. It is not a buffer-length sweep or a joint active+lost low matching pool. A longer low-score observation chain can continue because last_seen updates after every accepted observation; k does not cap total track lifetime or time since last high-score detection.',
  'Example: observed frame10, absent11/12/13, low box at14 ->3 missed frames. k3 permits a recovery attempt if IoU>=.50 and assignment allows it. It does not guarantee acceptance or correct identity. Frame-based windows have different duration at14 versus30FPS.',
  'Frozen: same seven inspected MOT17 half-validation scenes2652 frames, MOT YOLOX caches, own NumPy Kalman/IoU/Hungarian/lifecycle, high.60 low.10, highIoU.30 lowIoU.50, raw matched output boxes. No detector inference/training/neural network added; no independent unseen evaluation.',
  '', 'COMBINED: gap | FP | FN | IDSW | Frag | IDF1 | HOTA | MOTA']
 for q in rows:lines.append(q['variant']+' | '+' | '.join(f'{float(q[k]):.4f}' if k in ['IDF1','HOTA','MOTA'] else q[k] for k in ['FP','FN','IDSW','Frag','IDF1','HOTA','MOTA']))
 lines+=['','DELTA VERSUS GAP0: gap | dFP | dFN | dIDSW | dFrag | dIDF1 | dHOTA']
 for q in deltas:lines.append(q['variant']+' | '+' | '.join(f'{q[k]:+.4f}' if k in ['IDF1','HOTA'] else f'{q[k]:+.0f}' for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']))
 lines+=['','EXTRA RECOVERY OUTCOMES: same_previous_GT / CLEAR_FP / cross_GT_owner_change / ignored',
  'GT used only AFTER tracking. A current matched tracker whose previous most recent CLEAR GT owner is unchanged counts same_previous_GT. This is a benchmark ownership proxy, not proof of true identity through all occluded frames. Ignored means filtered by dataset preprocessing; excluded from ordinary FP/TP evaluation. No augmented labels or GT enters runtime.']
 for q in outcomes:lines.append(str(q))
 lines+=['gap3 selects308 extra recovery associations:129 keep previous GT owner,130 are CLEAR false positives,16 change GT owner,33 are ignored. Extra event counts are NOT the global metric delta: recovery changes later Kalman states/trajectories and future associations. Each variant has its own candidate population.',
  '', 'PER-SCENE HETEROGENEITY',
  'gap3 improves IDF1/HOTA in scenes04,09,13, but worsens both in02,05,10,11. It is not uniformly bad in every scene. Scene02 IDF1 changes-3.696 points and IDSW+19; combined results use proper whole-sequence metric aggregation, not a mean of scene scores.',
  'The observed outcome mix demonstrates the trade-off. Longer eligibility creates additional valid recoveries AND additional false/other-owner associations. Motion prediction drifting toward another person or ambiguous low boxes are plausible mechanisms, but this sweep does not isolate a single causal explanation. No confidence interval or statistical significance claim is made.',
  '', 'VERIFICATION',
  '20 toy gap-boundary cases; active priority, no low-score births, high-score buffer unchanged, expiry respected. gap0 byte-for-byte equals original D on all7 scenes. All28 CLEAR count/MOTA rows reverified. Same prediction/cache hashes and original core source retained.',
  '', 'မြန်မာလို ရှင်းလင်းချက်',
  'ဒီစမ်းသပ်မှုမှာ trackကိုသိမ်းထားသော bufferကို မတိုးပါ။ Low-score boxနဲ့ ဘယ်လောက်ပျောက်ထားသော trackကို ပြန်ချိတ်ခွင့်ပေးမလဲဆိုတာပဲ တိုးပါတယ်။ Active tracksကိုအရင်ချိတ်ပြီး ကျန် low boxesကိုသာ lost tracksအတွက် သုံးပါတယ်။',
  'Gap0က မူလ D modelပါ။ Gap1/2/3က ကြားမှာ observationsလွတ်ထားသော frame1/2/3ခုအထိ ထပ်ပြန်ချိတ်ခွင့်ပေးတာပါ။ Detectorကို frameအနည်းငယ်ကြာမှတစ်ခါ runတာ မဟုတ်ပါ။',
  'Gap3မှာ FN385ခုလျော့ပေမယ့် FP456ခု၊ IDSW26ခု၊ fragmentation91ခုတိုးပါတယ်။ IDF1နဲ့ HOTAလည်း ကျပါတယ်။ ဒါကြောင့် FNလျော့တာတစ်ခုတည်းနဲ့ improvedလို့မဆိုနိုင်ပါ။',
  'Extra recovery308ခုထဲ ယခင်GTownerတူ129ခု၊ CLEAR FP130ခု၊ GTownerပြောင်း16ခု၊ evaluatorကignoreလုပ်သော33ခုရှိပါတယ်။ ဒီ countတွေက metricdeltaနဲ့တူရမယ်လို့မဆိုပါ။ Updateတစ်ခုက နောက်framesတွေရဲ့ stateနဲ့ matchingကိုပါ ပြောင်းနိုင်ပါတယ်။',
  'Scene04/09/13မှာ IDF1/HOTAတိုးပေမယ့် sceneအားလုံးပေါင်းရလဒ်မှာတော့ကျပါတယ်။ ဒါကြောင့် currentreferenceကို gap0အတိုင်းထားပြီး ဒီsweepကို recovery window၏ trade-offအဖြစ် professorကိုရှင်းပြသင့်ပါတယ်။',
  '', '교수님께 설명하기',
  '“Track buffer는 유지하고, low-score box로 복구할 수 있는 누락 구간만0,1,2,3프레임으로 늘렸습니다. 기존 active track에 우선권을 주고 남은 box만 사용했습니다. 구간이 길어질수록 FN은 줄었지만 FP와 ID switch가 늘었고, 전체 IDF1과 HOTA는 낮아졌습니다. 일부 장면은 좋아졌지만 전체적으로는 기존 설정을 유지하는 것이 타당합니다. 따라서 이 결과는 복구 범위를 늘릴 때의 trade-off로 정리하겠습니다.”']
 (OUT/'report.txt').write_text('\n'.join(lines)+'\n')
 def table(rr,keys):return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(f'{float(q[k]):.3f}' if k in ['IDF1','HOTA','MOTA'] else str(q[k]))+'</td>' for k in keys)+'</tr>' for q in rr)+'</table></div>'
 body='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Low-score recovery gap experiment</title><style>body{font-family:Arial,"Myanmar Sangam MN",sans-serif;line-height:1.9;color:#183147;background:#edf3f7;margin:0}main{max-width:1200px;margin:25px auto;background:white;border-radius:18px;padding:30px}h1{line-height:1.5}h2{color:#147e78;margin-top:35px}.note{background:#fff1e8;padding:20px;border-left:5px solid #c27652}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px;border-bottom:1px solid #dce5ed;text-align:left}th{background:#edf3f7}.scroll{overflow:auto}img{width:100%;margin:15px 0}pre{white-space:pre-wrap;background:#f3f6f8;padding:18px;font-size:13px}a{color:#087e83}</style><main><small>25 November2026 · Own modular tracker · Single-factor experiment</small><h1>Low-score boxနဲ့ ပြန်ချိတ်ခွင့်ရသော<br>gapကို တိုးရင် ပိုကောင်းသလား?</h1><p class="note"><b>ဒီပေါင်းစပ်ရလဒ်မှာ မတိုးတက်ပါ။</b> Gapတိုးလျှင် FNလျော့သော်လည်း FP၊ IDSWနဲ့ fragmentationတိုးပြီး IDF1/HOTAကျပါတယ်။ လက်ရှိ referenceကို gap0အတိုင်းထားသင့်ပါတယ်။ ဒါက sceneအားလုံးအတွက် universal bestဟု မဆိုလိုပါ။</p><h2>၁။ ဘာကိုပြောင်းထားသလဲ?</h2><p>Track bufferကို sequence FPS frames—တစ်စက္ကန့်ခန့်—အတိုင်းထိန်းထားပါတယ်။ High-score matching၊ active trackရဲ့ low-score matchingနဲ့ thresholdsကို မပြောင်းပါ။ ကျန် low-score boxesကိုသာ lost tracksနဲ့ ထပ်ချိတ်ခွင့်ပေးထားပါတယ်။</p><pre>k = current_frame − last_seen_frame −1
Gap0: ယခင် frameမှာ observationရှိသော active trackအတွက်သာ low matching။
Gap1: အဲဒါအပြင် ကြားမှာ1 frameလွတ်သော lost trackကိုပါ ခွင့်ပြု။
Gap2: ကြားမှာ2 framesအထိ။
Gap3: ကြားမှာ3 framesအထိ။

ဥပမာ: Frame10တွေ့ →11/12/13မတွေ့ →14မှာ low boxရ
          =3 missed frames။ Gap3မှာ matchingစမ်းခွင့်ရပါတယ်။</pre><p>YOLOကို3framesကြာမှတစ်ခါ runခြင်း မဟုတ်ပါ။ Detector cacheကို frameတိုင်းအသုံးပြုပါတယ်။ kက trackတစ်ခုလုံးရဲ့ lifetime သို့မဟုတ် နောက်ဆုံးhigh-score boxနောက်ကာလကို မကန့်သတ်ပါ။ Recoveryရတိုင်း last_seenက updateဖြစ်ပါတယ်။</p><h2>၂။ Combined results</h2>'''
 body+=table(rows,['variant','FP','FN','IDSW','Frag','IDF1','HOTA','MOTA'])+'<img src="gap_comparison.png" alt="Recovery window metrics"><p>Gap3နှင့်gap0နှိုင်းလျှင် <b>FN−385၊ FP+456၊ IDSW+26၊ Frag+91</b> ဖြစ်ပါတယ်။ ထို့ကြောင့် FNတစ်ခုတည်းနဲ့ ဆုံးဖြတ်လို့မရပါ။</p><h2>၃။ Extra recoveryတွေ ဘာဖြစ်သလဲ?</h2>'
 body+=table([{k:(q.get(k) or '0') for k in ['variant','selected','same_previous_GT','CLEAR_FP','cross_GT_owner_change','ignored']} for q in outcomes],['variant','selected','same_previous_GT','CLEAR_FP','cross_GT_owner_change','ignored'])+'<img src="recovery_outcomes.png" alt="Extra recovery outcomes"><p>same_previous_GTသည် အရင် CLEAR GTownerနဲ့ ယခုownerတူခြင်းပါ။ လူတူကြောင်း အပြည့်အဝအတည်ပြုခြင်း မဟုတ်ပါ။ CLEAR_FPသည် evaluator၏ false-positive detection outputပါ။ ignoredသည် dataset preprocessingတွင် မရေတွက်သော outputsပါ။ Methodတစ်ခုစီ၏ trajectoryကကွာသဖြင့် ဒီcountတွေကို global metricdeltaနဲ့ တိုက်ရိုက်ညီမယ်လို့ မယူဆပါ။</p><h2>၄။ Sceneအလိုက် တူသလား?</h2><img src="scene_gap3_deltas.png" alt="Per-scene gap3 differences"><p>Gap3က scene04၊09၊13မှာ IDF1/HOTAတိုးသော်လည်း02၊05၊10၊11မှာကျပါတယ်။ ဒီ sceneများကို ယခင်ကကြည့်ထားပြီးဖြစ်လို့ independent validation သို့မဟုတ် best settingရွေးပြီးသားဟု မဆိုပါ။</p><h2>၅။ Professorကို ရှင်းပြရန်</h2><p>“Track buffer는 유지하고, low-score box로 복구할 수 있는 누락 구간만0,1,2,3프레임으로 늘렸습니다. 기존 active track에 우선권을 주고 남은 box만 사용했습니다. 구간이 길어질수록 FN은 줄었지만 FP와 ID switch가 늘었고, 전체 IDF1과 HOTA는 낮아졌습니다. 따라서 이 결과는 복구 범위를 늘릴 때의 trade-off로 정리하겠습니다.”</p><h2>စစ်ဆေးထားသောအရာ</h2><p>Gap0သည် မူလ D outputနဲ့ scenes7ခုလုံးမှာ byte-for-byteတူပါတယ်။ Gap boundary20cases၊ active priority၊ no low-score births၊ high-score bufferနဲ့ lifecycle expiryကို စစ်ပြီး CLEAR count/MOTA rows28ခုကို ပြန်တိုက်ထားပါတယ်။ Original modular trackerကို မပြောင်းပါ။</p><p>ဒီ experimentက ရှိပြီးသား MOT YOLOX cachesပေါ်က own-tracker analysisပါ။ YOLOv8n/YOLO11nကို အသစ်runခြင်း၊ neural modelအသစ် trainခြင်း မပါပါ။</p><p><a href="report.txt">Full report</a> · <a href="metrics.csv">Per-scene metrics</a> · <a href="scene_deltas_vs_gap0.csv">Scene deltas</a> · <a href="selected_recovery_outcomes.csv">Every extra recovery</a> · <a href="verification_checks.json">Checks</a> · <a href="plan.json">Protocol</a></p></main></html>'
 (OUT/'report_my.html').write_text(body);print(OUT/'report_my.html')

def plot(rows,outcomes,scene_deltas):
 os.environ['MPLCONFIGDIR']='/private/tmp/bytetrack_audit_mpl';import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained');xx=np.arange(4)
 for ax,key in zip(axes.flat,['FN','FP','IDSW','Frag','IDF1','HOTA']):
  vals=[float(q[key]) for q in rows];ax.plot(xx,vals,'o-',color='#168b7a',lw=2);ax.set_xticks(xx,['0','1','2','3']);ax.set_xlabel('Allowed intervening missed frames');ax.set_title(key+(' (higher better)' if key in ['IDF1','HOTA'] else ' (lower better)'));ax.grid(alpha=.15);ax.margins(x=.12,y=.25)
  for i,v in enumerate(vals):ax.annotate(f'{v:.3f}' if key in ['IDF1','HOTA'] else str(int(v)),(i,v),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9)
 fig.suptitle('Longer low-score recovery window: fewer FN, worse combined identity metrics',fontsize=16,weight='bold');fig.savefig(OUT/'gap_comparison.png',dpi=170);plt.close(fig)
 fig,ax=plt.subplots(figsize=(10,5),layout='constrained');bottom=np.zeros(4)
 for key,label,col in [('same_previous_GT','Same previous GT owner','#168b7a'),('CLEAR_FP','CLEAR false positive','#c86670'),('cross_GT_owner_change','Different previous GT owner','#d49b48'),('ignored','Ignored by preprocessing','#a3afbc')]:
  values=np.array([int(q.get(key) or 0) for q in outcomes]);ax.bar(xx,values,bottom=bottom,label=label,color=col);bottom+=values
 ax.set_xticks(xx,['Gap0','Gap1','Gap2','Gap3']);ax.set_ylabel('Selected extra recovery associations');ax.set_title('Extra recoveries include correct-owner matches and false/other-owner outputs');ax.legend(fontsize=9);fig.savefig(OUT/'recovery_outcomes.png',dpi=170);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained');rr=[q for q in scene_deltas if q['variant']=='gap3']
 for ax,key in zip(axes,['IDF1','HOTA']):
  vals=[q[key] for q in rr];ax.bar(range(7),vals,color=['#168b7a' if v>=0 else '#c86670' for v in vals]);ax.axhline(0,color='#52657b');ax.set_xticks(range(7),[q['sequence'][6:8] for q in rr]);ax.set_xlabel('MOT17 scene');ax.set_ylabel('Gap3 minus gap0 (points)');ax.set_title(key+' change; above0 better');ax.grid(axis='y',alpha=.15)
 fig.suptitle('Effects differ across scenes; combined results are not a mean of scene scores',fontsize=14);fig.savefig(OUT/'scene_gap3_deltas.png',dpi=170);plt.close(fig)
if __name__=='__main__':main()
