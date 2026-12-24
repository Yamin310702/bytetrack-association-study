from pathlib import Path
import json,csv,statistics,os,html
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/matplotlib-v59')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';ARMS=['frozen','e01','e02','e04','e08'];NAMES=['Frozen YOLO','Epoch 1','Epoch 2','Epoch 4','Epoch 8'];METRICS=['IDF1','HOTA','FP','FN','IDSW','Frag'];COLORS=['#29475d','#91b1bc','#cb9d5e','#358f8a','#8268a5']
def read(p):
 with p.open(newline='') as h:return list(csv.DictReader(h))
def save(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False))
def write(p,rows):
 with p.open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 track=read(OUT/'tracking/validation_development_half/combined_metrics.csv');det=[r for r in read(OUT/'detection_metrics.csv') if r['sequence']=='COMBINED_SEQ'];means=[];dmeans=[]
 for arm in ARMS:
  rows=[r for r in track if r['variant'].startswith(arm+'_s')];dd=[r for r in det if r['variant'].startswith(arm+'_s')];assert len(rows)==len(dd)==3
  means.append(dict(arm=arm,**{m:statistics.mean(float(r[m]) for r in rows) for m in METRICS}));dmeans.append(dict(arm=arm,**{m:statistics.mean(float(r[m]) for r in dd) for m in ['TP','FP','FN','precision','recall']}))
 selected=max(means[1:],key=lambda r:(r['HOTA'],r['IDF1'],-r['IDSW'],-int(r['arm'][1:])))
 baseline=next(r for r in means if r['arm']=='e02');deltas=[dict(arm=r['arm'],**{m:r[m]-baseline[m] for m in METRICS}) for r in means]
 write(OUT/'tracking_seed_means.csv',means);write(OUT/'detection_seed_means.csv',dmeans);write(OUT/'delta_vs_epoch2.csv',deltas)
 pareto=[]
 for r in means[1:]:
  dominated=any(all((q[m]>=r[m] if m in ['IDF1','HOTA'] else q[m]<=r[m]) for m in METRICS) and any(q[m]!=r[m] for m in METRICS) for q in means[1:] if q['arm']!=r['arm'])
  if not dominated:pareto.append(r['arm'])
 pairs={arm:{str(seed):{m:float(next(r for r in track if r['variant']==f'{arm}_s{seed}')[m])-float(next(r for r in track if r['variant']==f'e02_s{seed}')[m]) for m in METRICS} for seed in [20261201,20261202,20261203]} for arm in ARMS[1:]}
 summary=dict(training_runs=3,epochs_each=8,updates_each=792,epoch2_tensor_exact_all_seeds=True,tracking_means=means,detection_means=dmeans,delta_vs_epoch2=deltas,paired_deltas_vs_epoch2=pairs,development_selected_global_epoch=int(selected['arm'][1:]),selection_criterion='MeanHOTA,thenIDF1,fewerIDSW,earlier epoch on reused09/13development',Pareto_epochs_all_six_metrics=pareto,independent_confirmation=False,thresholds_recalibrated=False,optimizer_states_saved=True)
 summary['epoch8_minus_selected']={m:next(r for r in means if r['arm']=='e08')[m]-selected[m] for m in METRICS}
 summary['interpretation']='At this fixed setup, epoch4 has highest meanHOTA andIDF1. Versus epoch2:IDSW70to56,FN2744.33to2719.67,Frag113to107.67,butFP529.67to558.67. Epoch8 lowersFNfurtherbutworsensIDSW/Frag/IDF1/HOTA versus4. This does not prove overfitting is the sole cause.'
 save(OUT/'summary.json',summary);save(OUT/'selection.json',dict(epoch=int(selected['arm'][1:]),development_only=True,criteria=summary['selection_criterion'],all_seed_checkpoints={str(s):str(OUT/'models'/selected['arm']/f's{s}'/'final.pt') for s in [20261201,20261202,20261203]},metrics=selected,no_best_seed_selection=True,not_independent_test=True))
 fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
 for ax,m in zip(axes.flat,METRICS):
  vv=[r[m] for r in means];ax.bar(range(5),vv,color=COLORS);ax.set_xticks(range(5),['Frozen','E1','E2','E4','E8']);ax.set_title(m+(' ↑' if m in ['IDF1','HOTA'] else ' ↓'));ax.set_ylim(0,max(vv)*1.18);ax.spines[['top','right']].set_visible(False)
  for i,v in enumerate(vv):ax.text(i,v+max(vv)*.02,f'{v:.3f}' if m in ['IDF1','HOTA'] else f'{v:,.1f}',ha='center',fontsize=9)
 fig.suptitle('V59 · Does more detection-only YOLO training help?\nThree-seed means · Reused development, 636 frames · Same tracker/thresholds',fontsize=14);fig.savefig(OUT/'tracking_comparison.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
 for ax,m in zip(axes,['recall','precision','FN']):
  vv=[r[m] for r in dmeans];ax.bar(range(5),vv,color=COLORS);ax.set_xticks(range(5),['Frozen','E1','E2','E4','E8']);ax.set_title('Detection '+m+(' ↓' if m=='FN' else ' ↑'));ax.set_ylim(0,max(vv)*1.18)
  for i,v in enumerate(vv):ax.text(i,v+max(vv)*.02,f'{v:.2f}',ha='center',fontsize=9)
 fig.suptitle('Score floor 0.1 · GT matching IoU 0.5 · Coverage, not AP',fontsize=13);fig.savefig(OUT/'detection_comparison.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
 for ax,seed in zip(axes,[20261201,20261202,20261203]):
  rr=read(OUT/'curves'/f's{seed}.csv');ax.plot([int(r['epoch']) for r in rr],[float(r['detection_loss']) for r in rr],marker='o',color='#178e87');ax.axvline(2,color='#ca9a51',ls='--',label='Previous E2');ax.set_title(f'Seed {seed}');ax.set_xlabel('Epoch');ax.set_ylabel('Pair validation detection loss');ax.legend(fontsize=8)
 fig.savefig(OUT/'validation_loss.png',dpi=160);plt.close(fig)
 def table(rows,cols):
  x='<table><tr><th>Model</th>'+''.join(f'<th>{m}</th>' for m in cols)+'</tr>'
  for name,r in zip(NAMES,rows):x+=f'<tr><td>{name}</td>'+''.join(f'<td>{r[m]:,.3f}</td>' for m in cols)+'</tr>'
  return x+'</table>'
 choice=int(selected['arm'][1:]);sd=next(r for r in deltas if r['arm']==selected['arm'])
 h='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V59 — More YOLO training</title><style>body{font-family:"Myanmar Sangam MN","Noto Sans Myanmar",Arial,sans-serif;line-height:1.95;background:#edf3f5;color:#243d4b;margin:0}main{max-width:1100px;margin:auto;padding:32px;background:white}h2{margin-top:35px}.box{padding:20px;background:#e8f4f0;border-left:5px solid #178e87}.warn{background:#fff4e5;border-color:#c89550}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:10px;border-bottom:1px solid #d9e4e9;text-align:left}th{background:#eef4f7}img{width:100%}pre{padding:18px;background:#f2f6f8;line-height:1.8;overflow:auto}a{color:#087d83}</style><main><p>2026-12-12 · V59 · Detection-only YOLO epoch study</p><h1>ပို train လုပ်ရင် ပိုကောင်းလာသလား?</h1>
<div class="box"><b>ဒီ setup မှာ epoch 2 မှ 4 သို့ ပို train လုပ်ခြင်းက ကူညီသည်။ Epoch 8 က ပိုကောင်းမလာပါ။</b><p>Epoch 4 တွင် mean IDF1/HOTA အမြင့်ဆုံးရပြီး epoch 2 ထက် IDSW၊ FN၊ Frag လျော့သည်။ FP အနည်းငယ်တိုးသည်။ Epoch 8 တွင် FN ထပ်လျော့ပေမယ့် IDF1/HOTA ကျ၍ IDSW/Frag ပြန်တိုးသည်။ ဒါကြောင့် training အဆုံးဆုံး checkpoint ကို အလိုအလျောက် မရွေးသင့်ပါ။</p><p>Epoch 1 / 2 / 4 / 8 အားလုံးကို seed သုံးခုလုံးဖြင့် စမ်းထားသည်။ Data၊ architecture၊ optimizer၊ learning rates၊ thresholds နှင့် downstream V31 tracker ကို တူညီစွာ ထိန်းထားသည်။ ပြောင်းလဲထားသည်မှာ training အကြိမ်ရေသာ ဖြစ်သည်။</p></div>
<h2>၁။ Tracking ရလဒ်</h2><div class="scroll">'''+table(means,METRICS)+'''</div><img src="tracking_comparison.png" alt="More epochs: all six tracking metrics">
'''+f'<p>Predeclared mean-HOTA criterion အရ development ပေါ်တွင် ရွေးသော global checkpoint သည် <b>epoch {choice}</b> ဖြစ်သည်။ Seed အကောင်းဆုံးတစ်ခုကို ရွေးထားခြင်း မဟုတ်ဘဲ epoch တစ်ခုတည်းကို seed သုံးခုလုံးအတွက် သုံးသည်။ မူလ epoch 2 နှင့် နှိုင်းယှဉ်လျှင် IDF1 {sd["IDF1"]:+.3f}၊ HOTA {sd["HOTA"]:+.3f} points၊ IDSW {sd["IDSW"]:+.1f}၊ FN {sd["FN"]:+.1f} ဖြစ်သည်။</p>'+'''
<p>ဒါသည် မြင်ပြီးသား MOT17-09/13 windows 636 frames ပေါ်မှ development selection ဖြစ်သည်။ Independent test အသစ် မဟုတ်ပါ။ Count ဒဿမများသည် seed သုံးခု၏ ပျမ်းမျှ ဖြစ်သည်။ FN သည် မဖမ်းမိသော person-frame အရေအတွက်ဖြစ်၍ လူတစ်ဦးကို frames များစွာ လွတ်လျှင် အကြိမ်များစွာ ရေတွက်သည်။ Unique လူအရေအတွက် မဟုတ်ပါ။ IDF1/HOTA ကို frame chunks များ၏ ပျမ်းမျှဖြင့် တွက်ထားခြင်း မဟုတ်ဘဲ full-sequence evaluator ကို အရင်တွက်ထားသည်။</p>
<h2>၂။ Metric တစ်ခုတည်းနဲ့ အကောင်းဆုံးလို့ မပြောရသည့် အကြောင်း</h2>
<p>ပို train လုပ်ရာတွင် FP၊ FN၊ IDSW နှင့် Frag တို့ အတူတူ တိုးတက်မည်ဟု မသေချာပါ။ Mean HOTA မြင့်သော checkpoint ကို ရွေးနိုင်သော်လည်း လူလွတ်ခြင်း FN ကို ဦးစားပေးမည်ဆိုလျှင် အခြား epoch ကို စဉ်းစားရနိုင်သည်။ Epoch အားလုံး၏ paired seed deltas ကို သိမ်းထားသည်။</p>
<p>Epoch 4 နှင့် 2 ကို နှိုင်းလျှင် IDSW သည် seeds သုံးခုလုံးတွင် လျော့ပြီး HOTA လည်း သုံးခုလုံး တက်သည်။ သို့သော် seed 20261202 တွင် HOTA တိုးမှု 0.018 points သာရှိပြီး IDF1 က 0.925 points ကျသည်၊ Frag က 7 တိုးသည်။ ထို့ကြောင့် ပျမ်းမျှတိုးတက်ခြင်းကို seed အားလုံး၏ metrics အားလုံး တိုးတက်ခြင်းဟု မယူဆပါနှင့်။</p>
'''+f'<p>ခြောက်မျိုးလုံးအပေါ် အခြား tested epoch တစ်ခုက အားလုံးမကျော်နိုင်သော Pareto checkpoints: <b>{html.escape(", ".join(pareto))}</b>။ ဒါက အားလုံးအတွက် universal best ဟု ဆိုလိုခြင်း မဟုတ်ပါ။</p>'+'''
<h2>၃။ Detection coverage ကို သီးခြားစစ်ခြင်း</h2><div class="scroll">'''+table(dmeans,['TP','FP','FN','precision','recall'])+'''</div><img src="detection_comparison.png" alt="Precision recall trade-offs by training epoch"><p>Detection matching IoU 0.5၊ score floor 0.1၊ NMS IoU 0.7 ဖြစ်သည်။ Valid / ignored GT ကို TrackEval preprocessing ဖြင့် ကိုင်တွယ်ပြီး per-frame maximum-cardinality matching သုံးသည်။ ဒီကိန်းများသည် AP/mAP မဟုတ်ပါ။ Detection FN နှင့် tracker output FN ကို သီးခြားကြည့်ပါ။</p>
<h2>၄။ မူလ epoch 2 ကို ဘာကြောင့် ပြန်စခဲ့သလဲ?</h2><p>V58 checkpoint တွင် optimizer state မပါသဖြင့် weights တစ်ခုတည်းမှ AdamW ကို reset လုပ်ပြီး ဆက်မစမ်းပါ။ မူလ seed / initialization / data order / optimizer / loss ဖြင့် အစမှ ပြန် train လုပ်ပြီး epoch 2 တွင် <b>model tensors အားလုံး archived V58 နှင့် အတိအကျတူ</b> ကြောင်း seeds သုံးခုလုံး စစ်ပြီးမှ epoch 3–8 ကို ဆက်ထားသည်။ Optimizer ကို epoch 2 တွင် reset မလုပ်ပါ။ Epoch 1 / 2 / 4 / 8 တွင် optimizer state ကိုပါ သိမ်းထားသည်။</p>
<h2>၅။ Training setup</h2><p>တစ်ခုတည်းသော detection-only model family ကို seed သုံးခုအတွက် epoch 8 အထိ train ထားသည်။ Run တစ်ခုလျှင် 99 image pairs × 8 epochs = 792 optimizer steps ဖြစ်သည်။ ပုံအသစ် သို့မဟုတ် လူအသစ် မထည့်ပါ။ Training data သည် MOT17-04/05/11 first halves မှ 99 image pairs / 325 identity pairs အတူတူဖြစ်သည်။</p>
<pre>Raw training image pair (320)
        ↓
YOLO [only neck layers 15/18/21 and Detect 22 trainable]
        ├─ Detection loss → YOLO update
        └─ P3 descriptors [detached] → auxiliary identity head update

Inference (640): updated YOLO → fixed OSNet → fixed V31 → IDs

Same AdamW: YOLO LR 1e-5; auxiliary head LR 1e-3
BN running stats / backbone / DFL fixed; no LR schedule or augmentation</pre>
<p>Identity head အသစ်သည် ဒီ study တွင် auxiliary သာဖြစ်ပြီး inference matching အတွက် မသုံးပါ။ Identity loss သည် detached features ကြောင့် YOLO ဆီ gradient မပို့ပါ။ Detection loss ကသာ YOLO ကို update လုပ်သည်။ V31 loss ကို YOLO ဆီ တိုက်ရိုက် backpropagate လုပ်ထားသော end-to-end tracker ဟု မခေါ်ပါ။</p>
<h2>၆။ Validation loss နှင့် checkpoint ရွေးချယ်မှု</h2><img src="validation_loss.png" alt="Per-seed pair detection validation losses"><p>Pair validation loss ကို epoch တိုင်း မှတ်တမ်းတင်သည်။ သို့သော် loss တစ်ခုတည်းနဲ့ tracking ပိုကောင်းကြောင်း မကောက်ပါ။ အရင်သတ်မှတ်ထားသော epoch 1/2/4/8 အားလုံးကို whole-video tracking ဖြင့် စစ်ပြီး seed ပျမ်းမျှ HOTA၊ ထို့နောက် IDF1၊ IDSW နည်းခြင်း၊ earlier epoch အစဉ်ဖြင့် global epoch ရွေးသည်။</p>
<div class="box warn"><b>သက်သေ၏ အကန့်အသတ်</b><p>ဒီ scenes များကို ထပ်ခါတလဲလဲ ကြည့်ထားပြီးဖြစ်၍ development ပေါ် overfit ရွေးချယ်မှု ဖြစ်နိုင်သည်။ Confidence score calibration ပြောင်းခြင်းက FP/recall အချိုးကို ပြောင်းနိုင်သည်။ Matched-recall / matched-FP threshold control မလုပ်ရသေးပါ။ မသုံးဖူးသော labeled data ဖြင့် အတည်ပြုမပြီးမချင်း “နောက်ဆုံးအကောင်းဆုံး model” ဟု မခေါ်ပါနှင့်။ MOT training annotations သည် pedestrian-only ဖြစ်ပြီး COCO အခြား classes / ignore-region training mask အပြည့်မပါပါ။</p></div>
<h2>၇။ Evidence နှင့် models</h2><ul><li><a href="summary.json">Full summary / per-seed paired deltas</a> · <a href="selection.json">Global development selection</a> · <a href="plan.json">Locked experiment plan</a></li><li><a href="tracking_seed_means.csv">Tracking means</a> · <a href="detection_seed_means.csv">Detection means</a> · <a href="delta_vs_epoch2.csv">Changes versus epoch 2</a></li><li><a href="tracking/validation_development_half/combined_metrics.csv">Raw seed metrics</a> · <a href="detection_metrics.csv">Raw detection coverage</a></li>'''
 for seed in [20261201,20261202,20261203]:
  h+=f'<li>Seed {seed}: <a href="parity/s{seed}.json">Exact epoch 2 parity</a> · <a href="curves/s{seed}.csv">Loss curve data</a>'
  for ep in [1,2,4,8]:h+=f' · <a href="models/e{ep:02d}/s{seed}/final.pt">Epoch {ep} + optimizer</a>'
  h+='</li>'
 h+='</ul><p>Epoch 8 တွင် ဆိုးသွားခြင်းက small-data overfitting သို့မဟုတ် score/box distribution shift နှင့် ကိုက်ညီနိုင်သော်လည်း၊ error cases ကို သီးခြားမစစ်ဘဲ အကြောင်းရင်းတစ်ခုတည်းကြောင့်ဟု မဆိုပါ။ YOLO/detection loss သည် Ultralytics၊ OSNet သည် pretrained author model ဖြစ်ပြီး ကိုယ်ပိုင် code သည် training integration၊ ROI/MLP နှင့် KF/Hungarian/V31 tracker ဖြစ်သည်။</p><p><a href="training_checks.json">Training / optimizer checks</a> · <a href="inference_checks.json">Inference checks</a> · <a href="../../yolo_unfreeze_v58/results/report_my.html">Previous V58 study</a></p></main></html>';(OUT/'report_my.html').write_text(h);print(json.dumps(summary,indent=2,ensure_ascii=False));print('REPORT COMPLETE')
if __name__=='__main__':main()
