from pathlib import Path
import os,json,csv,statistics,html
HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
os.environ['MPLCONFIGDIR']=str(HERE/'.mplconfig');os.environ['XDG_CACHE_HOME']=str(HERE/'.cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=list(csv.DictReader((OUT/'means.csv').open()));keys=['IDF1','HOTA','FP','FN','IDSW','Frag'];deltas=[]
for phase in ['train_development_full','validation_development_half']:
 base=next(r for r in rows if r['phase']==phase and r['sequence']=='COMBINED_SEQ' and r['mode']=='baseline')
 for mode in ['motion','motion_appearance']:
  new=next(r for r in rows if r['phase']==phase and r['sequence']=='COMBINED_SEQ' and r['mode']==mode)
  deltas.append(dict(phase=phase,mode=mode,**{k:float(new[k])-float(base[k]) for k in keys}))
with (OUT/'deltas.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(deltas[0]));w.writeheader();w.writerows(deltas)
fig,axes=plt.subplots(2,3,figsize=(13,7))
for ax,key in zip(axes.flat,keys):
 for j,phase in enumerate(['train_development_full','validation_development_half']):
  rr=[r for r in deltas if r['phase']==phase];x=[i+(j-.5)*.34 for i in range(2)];y=[r[key] for r in rr]
  bars=ax.bar(x,y,width=.32,color=['#4f62c0','#d17b58'][j],label=['Development 04/05/11','Validation 09/13'][j])
  for b,val in zip(bars,y):ax.annotate(f'{val:+.3f}' if key in ['IDF1','HOTA'] else f'{val:+.1f}',(b.get_x()+b.get_width()/2,val),xytext=(0,4 if val>=0 else -12),textcoords='offset points',ha='center',fontsize=8)
 ax.axhline(0,color='#666',lw=.7);ax.set_xticks([0,1],['Motion','Motion + appearance']);ax.set_title(key+(' (higher is better)' if key in ['IDF1','HOTA'] else ' (lower is better)'));ax.margins(y=.3)
axes[0,0].legend(fontsize=8);fig.suptitle('Gate-only intervention: change from the unchanged V31/K4 baseline',fontsize=15);fig.text(.03,.01,'Means over 3 fixed seeds; previously used development data. No training, no independent test, no significance claim.',fontsize=10);fig.tight_layout(rect=[0,.04,1,.94]);fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
checks=json.loads((OUT/'checks.json').read_text())
raw=list(csv.DictReader((OUT/'metrics.csv').open()));paired=[]
for r in raw:
 if r['variant'].startswith('baseline_'):continue
 mode,seed=r['variant'].rsplit('_s',1)
 base=next(q for q in raw if q['phase']==r['phase'] and q['sequence']==r['sequence'] and q['variant']=='baseline_s'+seed)
 paired.append(dict(phase=r['phase'],sequence=r['sequence'],mode=mode,seed=seed,**{k:float(r[k])-float(base[k]) for k in keys}))
with (OUT/'paired_seed_deltas.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(paired[0]));w.writeheader();w.writerows(paired)
receipts=[]
for f in (OUT/'tracking').glob('*/MOT17/trackers/*/data/*.json'):
 q=json.loads(f.read_text());receipts.append(dict(phase=f.parts[-6],sequence=f.stem,mode=q['mode'],seed=q['seed'],added_edges=q['added_edges'],baseline_archive_exact=q['baseline_archive_exact']))
with (OUT/'gate_counts.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(receipts[0]));w.writeheader();w.writerows(receipts)

summary=[]
for r in deltas:
 summary.append(r)
(OUT/'summary.json').write_text(json.dumps(dict(checks=checks,deltas=summary,interpretation='Gate expansion alone; evaluate full trade-offs. Candidate set shift can affect frozen MLP scores. No independent generalization or calibrated-gate claim.'),indent=2))
def table(rr):
 return '<table><tr>'+''.join('<th>'+x+'</th>' for x in ['နည်းလမ်း','IDF1 ↑','HOTA ↑','FP ↓','FN ↓','IDSW ↓','Frag ↓'])+'</tr>'+''.join('<tr><td>'+html.escape(r['mode'])+'</td>'+''.join('<td>'+f'{float(r[k]):,.3f}'+'</td>' for k in keys)+'</tr>' for r in rr)+'</table>'
body='''<h1>Step 2 — Gap Candidate Gate Experiment</h1><p>ရက်စွဲ: 2026-12-11 • မူလ V31/K4 model ကို မပြောင်းဘဲ candidate gate ကိုသာ စမ်းထားသည်။</p>
<h2>၁။ ဘာကို စမ်းသလဲ?</h2><p>GT Gate Audit တွင် gap ရှိသော clean-source/clean-target အုပ်စုငယ်၌ IoU gate ကြောင့် မှန်ကန်သော candidate ပယ်ခံရမှု တွေ့ခဲ့သည်။ ယခုက candidate ပိုဝင်ခွင့်ပေးလျှင် tracking တကယ် ကောင်းလာသလားဟု စမ်းခြင်းဖြစ်သည်။</p>
<ul><li><b>baseline:</b> မူလ IoU gate — high 0.30၊ low/recovery 0.50။</li><li><b>motion:</b> မူလ gate ကို ဆက်ထားပြီး gap ≥ 1 ရှိလျှင် squared Mahalanobis distance ≤ 9.4877 ဖြစ်သော candidate ကို ထပ်ဝင်ခွင့်ပေးသည်။</li><li><b>motion_appearance:</b> အထက်ပါ distance ကိုက်သည့်အပြင် EMA appearance cosine ≥ 0.80 ဖြစ်မှ candidate ထပ်ထည့်သည်။ Feature မရှိလျှင် ထပ်မထည့်ပါ။</li></ul>
<h2>၂။ Equation နှင့် process</h2><p>S = H P⁻ Hᵀ + R; r = z − H x⁻; d² = rᵀ S⁻¹ r.</p><p>z နှင့် Hx⁻ သည် [center x, center y, width, height] ဖြစ်သည်။ P⁻ က ခန့်မှန်းချက် မသေချာမှု၊ R က observation noise ဖြစ်သည်။ Inverse တိုက်ရိုက်မတွက်ဘဲ linear solve ဖြင့် တွက်သည်။</p><p>New allowed = Original IoU allowed OR [gap ≥ 1 AND d² ≤ 9.4877 AND (appearance variant ဖြစ်လျှင် cosine ≥ 0.80)]။ ဒီ threshold သည် 4D Gaussian assumption အောက် conventional 95% chi-square cutoff ဖြစ်ပြီး မိမိ KF တွင် calibration ကောင်းကြောင်း သက်သေမပြထားပါ။</p><p>ဝင်ခွင့်ရသော candidate များကိုသာ မူလ MLP reward နှင့် Hungarian assignment က ဆက်ရွေးသည်။ Gate ဝင်ရုံဖြင့် match ဖြစ်မည်မဟုတ်ပါ။</p>
<h2>၃။ တူညီစွာ ထိန်းထားသောအရာများ</h2><p>YOLO detections၊ OSNet descriptors၊ V31 MLP weights၊ Kalman filter၊ score thresholds၊ track birth/confirmation၊ stage order၊ low-score recovery gap ≤ 4 နှင့် retention တို့ မပြောင်းပါ။ GT သည် evaluation အတွက်သာ ဖြစ်သည်။ Threshold sweep သို့မဟုတ် model retraining မလုပ်ထားပါ။</p>'''
for phase,title in [('train_development_full','Development: 04 / 05 / 11 — full scenes'),('validation_development_half','Validation: 09 / 13 — original validation windows')]:
 body+='<h2>'+title+'</h2>'+table([r for r in rows if r['phase']==phase and r['sequence']=='COMBINED_SEQ'])
body+='''<h2>၄။ မူလနည်းနှင့် ကွာခြားချက်</h2><img src="comparison.png" alt="Metric changes"><p>IDF1/HOTA အတွက် အပေါင်းက ပိုကောင်းပြီး FP/FN/IDSW/Frag အတွက် အနုတ်က ပိုကောင်းသည်။ ကိန်းဂဏန်းများသည် seed ၃ ခု၏ ပျမ်းမျှဖြစ်သည်။ Scene metrics ကို ရိုးရိုးပျမ်းမျှ မလုပ်ပါ။ TrackEval combine_sequences ဖြင့် ပေါင်းပြီးနောက် seed mean တွက်သည်။</p>
<h2>၅။ အဓိပ္ပာယ်ကောက်ရာတွင် သတိပြုရန်</h2><p>Gap ရှိသော်လည်း tracker ၏ stage eligibility ထဲ မဝင်သော track ကို ယခု rule က မထည့်ပါ။ အထူးသဖြင့် gap &gt; 4 တွင် low-score recovery ကို မချဲ့ထားပါ။ Existing IoU edges ကို မဖျက်ပါ။ Candidate များလာခြင်းက MLP input ဖြစ်သော candidate count နှင့် margins ကိုပါ ပြောင်းစေသောကြောင့် frozen MLP ၏ training distribution နှင့် ကွာနိုင်သည်။</p><p>စမ်းထားသည့် scenes သည် ယခင်အသုံးပြုပြီးသော development data ဖြစ်သည်။ Independent test သို့မဟုတ် statistically significant improvement ဟု မဆိုနိုင်ပါ။ မူလ audit ၏ GT ownership proxy သတ်မှတ်ချက်နှင့် ဤ report ၏ TrackEval identity metrics ကို မရောရပါ။</p>'''
body+='<h2>၆။ ရလဒ်ကို လွယ်လွယ်ရှင်းလျှင်</h2>'
for r in deltas:
 body+='<p><b>'+html.escape(r['phase']+' / '+r['mode'])+'</b>: IDF1 '+f"{r['IDF1']:+.3f}"+'၊ HOTA '+f"{r['HOTA']:+.3f}"+'၊ FP '+f"{r['FP']:+.1f}"+'၊ FN '+f"{r['FN']:+.1f}"+'၊ IDSW '+f"{r['IDSW']:+.1f}"+'၊ Frag '+f"{r['Frag']:+.1f}"+'။</p>'
body+='<p>Candidate gate ပြဿနာ ရှိကြောင်း audit က ပြခဲ့သော်လည်း gate ကို ပိုဖွင့်ရုံဖြင့် overall tracking ပိုကောင်းမည်ဟု မယူဆနိုင်ပါ။ FP၊ missed detections နှင့် identity continuity ကို အတူကြည့်ရပါမည်။ နောက်တစ်ဆင့်သည် added candidate များ၏ မှားချိတ်မှုနှင့် unmatched အမှားများကို ခွဲပြီး training-only labels ဖြင့် scorer/fusion ကို ပြန်လေ့ကျင့်ခြင်း ဖြစ်နိုင်သည်။ ယခုစမ်းသပ်မှုတွင် ယင်း training ကို မလုပ်ထားပါ။</p><p><a href="paired_seed_deltas.csv">Seed တစ်ခုချင်း baseline နှင့် ကွာခြားချက်</a> · <a href="gate_counts.csv">ထပ်ထည့်ထားသော candidate pairs</a></p>'
body+='<h2>စစ်ဆေးချက်များ</h2><pre>'+html.escape(json.dumps(checks,indent=2))+'</pre><p><a href="means.csv">Scene နှင့် combined metrics</a> · <a href="deltas.csv">Baseline differences</a> · <a href="plan.json">Locked plan</a> · <a href="checks.json">Checks</a></p>'
(OUT/'report_my.html').write_text('<!doctype html><html lang="my"><meta charset="utf-8"><title>Gap Gate Experiment</title><style>body{max-width:1100px;margin:40px auto;padding:0 24px;font:17px/1.9 sans-serif;color:#263247;background:#f7f8fc}h1,h2{color:#344b8e}table{border-collapse:collapse;background:white;width:100%}td,th{padding:12px;border-bottom:1px solid #ddd;text-align:right}td:first-child,th:first-child{text-align:left}img{width:100%}pre{font-size:13px}</style>'+body+'</html>')
print(json.dumps(summary,indent=2));print('REPORT COMPLETE',OUT/'report_my.html')
