from pathlib import Path
import json,csv,collections,statistics,os,html
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/matplotlib-v62')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';ARMS=['control','tentative3','low_tracklet3','low_tracklet5'];NAMES=['Epoch4 control','Adopt high tentative · 3','Low tracklet · 3','Low tracklet · 5'];METRICS=['IDF1','HOTA','FP','FN','IDSW','Frag'];SEEDS=[20261201,20261202,20261203];COLORS=['#29475d','#c39a5a','#178e87','#8773b5']
def read(p):
 with p.open() as h:return list(csv.DictReader(h))
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def main():
 allrows=read(OUT/'tracking/validation_development_half/metrics.csv');rows=[r for r in allrows if r['sequence']=='COMBINED_SEQ'];means=[];checks={};events=json.loads((OUT/'pending_events.json').read_text());audit=json.loads((OUT/'audit_summary.json').read_text())
 for a in ARMS:
  rr=[r for r in rows if r['variant'].startswith(a+'_s')];assert len(rr)==3;means.append(dict(arm=a,**{m:statistics.mean(float(r[m]) for r in rr) for m in METRICS}))
 for a in ARMS[1:]:
  per={}
  for seed in SEEDS:
   r=next(r for r in rows if r['variant']==f'{a}_s{seed}');b=next(r for r in rows if r['variant']==f'control_s{seed}');delta={m:float(r[m])-float(b[m]) for m in METRICS};per[str(seed)]=dict(delta=delta,FN_not_worse=delta['FN']<=0,IDSW_not_worse=delta['IDSW']<=0,IDF1_not_worse=delta['IDF1']>=-1e-9,HOTA_not_worse=delta['HOTA']>=-1e-9)
  r=next(r for r in means if r['arm']==a);core=r['FN']<means[0]['FN'] and all(x['FN_not_worse'] and x['IDSW_not_worse'] for x in per.values());quality=core and all(x['IDF1_not_worse'] and x['HOTA_not_worse'] for x in per.values());seqsafe=True
  for seed in SEEDS:
   for scene in ['MOT17-09-FRCNN','MOT17-13-FRCNN']:
    x=next(r for r in allrows if r['variant']==f'{a}_s{seed}' and r['sequence']==scene);b=next(r for r in allrows if r['variant']==f'control_s{seed}' and r['sequence']==scene);seqsafe &= int(x['IDSW'])<=int(b['IDSW'])
  checks[a]=dict(per_seed=per,core_FN_IDSW_goal_pass=bool(core),full_quality_pass=bool(quality),per_sequence_IDSW_not_worse=bool(seqsafe),pending_events=dict(collections.Counter(r['kind'] for r in events if r['variant'].startswith(a+'_s'))))
 eligible=[r for r in means[1:] if checks[r['arm']]['full_quality_pass']];selected=min(eligible,key=lambda r:(r['FN'],-r['HOTA'],-r['IDF1'],r['FP'],0 if r['arm'].endswith('5') else 1))['arm'] if eligible else None;summary=dict(means=means,checks=checks,selected_variant=selected,scope='AlreadyseenMOT09/13development636frames,3seeds. FixedcachedE4detectorandOSNet,V31;noNNtraining,noindependentconfirmation.',audit=audit,causal_limit='Changes are lifecycle intervention;currentconfirmedmatchingprefixretained,butpromotedtrackschangefuturecompetition. HiddenIDs mayrenumberfuturebirths;MOT metrics identity-permutationinvariant.');save(OUT/'summary.json',summary)
 with (OUT/'seed_means.csv').open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(means[0]));w.writeheader();w.writerows(means)
 fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
 for ax,m in zip(axes.flat,METRICS):
  vv=[r[m] for r in means];ax.bar(range(4),vv,color=COLORS);ax.set_xticks(range(4),['E4 control','Tentative3','Low3','Low5'],fontsize=9);ax.set_title(m+(' ↑' if m in ['IDF1','HOTA'] else ' ↓'));ax.set_ylim(0,max(vv)*1.18);ax.spines[['top','right']].set_visible(False)
  for i,v in enumerate(vv):ax.text(i,v+max(vv)*.02,f'{v:.3f}' if m in ['IDF1','HOTA'] else f'{v:,.1f}',ha='center',fontsize=9)
 fig.suptitle('V62 · Consistent low-score pending tracklets\nFixed epoch4 / same V31 · Three-seed means · Reused development, 636 frames',fontsize=14);fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
 examples=[];promotions=json.loads((OUT/'promotion_audit.json').read_text())
 for status in ['evaluated_TP','evaluated_FP']:
  rr=sorted([r for r in promotions if r['CLEAR_output_status']==status and r['source_kind']=='low_started'],key=lambda r:(r['sequence'],r['frame'],r['seed']))
  if not rr:rr=sorted([r for r in promotions if r['CLEAR_output_status']==status],key=lambda r:(r['sequence'],r['frame'],r['seed']))
  if not rr:continue
  r=rr[len(rr)//2];hist=r['history'];fig,axs=plt.subplots(1,len(hist),figsize=(3*len(hist),4),layout='constrained');axs=np.atleast_1d(axs);first=r['original_frame']-r['frame']+1
  for ax,(frame,b,score) in zip(axs,hist):
   original=first+frame-1;path=Path('/Users/yaminmyataung/Downloads/MOT17/train')/r['sequence']/'img1'/f'{original:06d}.jpg';im=np.asarray(Image.open(path).convert('RGB'));hh,ww=im.shape[:2];x0=max(0,int(b[0])-70);x1=min(ww,int(b[2])+70);y0=max(0,int(b[1])-60);y1=min(hh,int(b[3])+60);ax.imshow(im[y0:y1,x0:x1],extent=[x0,x1,y1,y0]);ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,lw=2,color='#dc9d33'));ax.set_xlim(x0,x1);ax.set_ylim(y1,y0);ax.axis('off');ax.set_title(f'Frame {original}\nScore {score:.3f}',fontsize=10)
  fig.suptitle(f'{r["variant"]} · {r["sequence"]} · T{r["track_id"]}\nPromotion frame status: {status}; history label: {r["history_label"]}',fontsize=12);file=f'example_{status}.png';fig.savefig(OUT/file,dpi=140);plt.close(fig);examples.append(dict(file=file,record=r))
 def table():
  x='<table><tr><th>Method</th>'+''.join(f'<th>{m}</th>' for m in METRICS)+'</tr>'
  for name,r in zip(NAMES,means):x+=f'<tr><td>{name}</td>'+''.join(f'<td>{r[m]:,.3f}</td>' for m in METRICS)+'</tr>'
  return x+'</table>'
 criteria='<table><tr><th>Method</th><th>Core FN/IDSW</th><th>Also IDF1/HOTA each seed</th><th>Per-scene IDSW</th><th>Promotions, all seeds</th></tr>'
 for name,a in zip(NAMES[1:],ARMS[1:]):
  r=checks[a];criteria+=f'<tr><td>{name}</td><td>{r["core_FN_IDSW_goal_pass"]}</td><td>{r["full_quality_pass"]}</td><td>{r["per_sequence_IDSW_not_worse"]}</td><td>{r["pending_events"].get("promotion",0)}</td></tr>'
 criteria+='</table>';verdict=f'သတ်မှတ်ထားသော per-seed FN/IDSW/IDF1/HOTA စည်းကမ်းကို ပြည့်မီသော variant: {selected}။ Development candidate သာဖြစ်ပြီး independent confirmation မရှိသေးပါ။' if selected else 'FN လျော့သော်လည်း variant သုံးမျိုးလုံးတွင် seed အချို့ သို့မဟုတ် အားလုံး၏ IDSW တိုးသဖြင့် မူလ FN/IDSW goal ကို မပြည့်မီပါ။ Epoch 4 control ကို ဆက်ထားသင့်သည်။'
 h='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V62 — Pending tracklet confirmation</title><style>body{font-family:"Myanmar Sangam MN","Noto Sans Myanmar",Arial,sans-serif;line-height:1.95;background:#edf3f5;color:#243d4b;margin:0}main{max-width:1120px;margin:auto;padding:32px;background:white}h2{margin-top:35px}.box{padding:20px;background:#e8f4f0;border-left:5px solid #178e87}.warn{background:#fff4e5;border-color:#c89550}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:10px;border-bottom:1px solid #d9e4e9;text-align:left}th{background:#eef4f7}img{width:100%}pre{padding:18px;background:#f2f6f8;line-height:1.8;overflow:auto}a{color:#087d83}</style><main><p>2026-12-13 · V62 · Fixed epoch4 lifecycle test</p><h1>Low-score detections တည်ငြိမ်လာမှ track ကို confirm လုပ်ခြင်း</h1><div class="box"><b>စမ်းသပ်ပြီးပါပြီ။</b><p>'''+verdict+'''</p></div><h2>၁။ ရလဒ်</h2><div class="scroll">'''+table()+'''</div><img src="comparison.png" alt="Pending-tracklet confirmation results"><p>Already-seen MOT17-09/13 windows 636 frames မှ seed သုံးခု၏ ပျမ်းမျှ ဖြစ်သည်။ FN/FP သည် person-frame counts ဖြစ်ပြီး unique လူအရေအတွက် မဟုတ်ပါ။ IDF1/HOTA မြင့်လေကောင်း၊ counts နည်းလေကောင်းသည်။</p><h2>၂။ မူလ goal ကို ပြည့်မီသလား?</h2><div class="scroll">'''+criteria+'''</div><p>Core goal: mean FN လျော့၊ seed တစ်ခုစီတွင် FN / IDSW မတိုး။ Full quality rule တွင် seed တစ်ခုစီ၏ IDF1 / HOTA မကျခြင်းကိုပါ လိုသည်။ Per-scene IDSW ကိုလည်း သီးခြားပြထားသည်။ စည်းကမ်းများကို metric မကြည့်မီ သတ်မှတ်ထားပြီး ရလဒ်ကြည့်ပြီး thresholds မပြောင်းထားပါ။</p>
<h2>၃။ Controls လေးမျိုး</h2><ul><li><b>Control:</b> မူလ epoch4 tracker ဖြစ်သည်။</li><li><b>Tentative3:</b> High-score မှ စထားပြီးသား tentative track ကို ordinary confirmation မရပြီး safe low-score match ရသောအခါ shadow pool သို့ လွှဲ၍ observations သုံးကြိမ် ဆက်တိုက်ရှိမှ confirm လုပ်သည်။ Low-score မှ pending အသစ် မစပါ။</li><li><b>Low3:</b> အထက်ပါအပြင် unused low-score boxes မှ hidden pending tracklet အသစ် စနိုင်ပြီး သုံးကြိမ် ဆက်တိုက် တည်ငြိမ်မှ confirm လုပ်သည်။</li><li><b>Low5:</b> Low3 နှင့်တူသော်လည်း ငါးကြိမ် ဆက်တိုက် လိုသည်။</li></ul>
<pre>Fixed epoch4 boxes + fixed OSNet
        ↓
Original confirmed high / low / K4 recovery / high confirmation
        ↓ only unused detections remain
Shadow pending pool: no output yet
        ↓ consecutive observations + geometry / appearance checks
3 or 5 observations + confidence quality
        ↓
Promote using same reserved ID → output CURRENT frame only
        ↓
Original confirmed tracking stages on later frames</pre>
<h2>၄။ Safety rules အတိအကျ</h2><p>Score floor 0.10၊ causal pending KF prediction IoU ≥0.50၊ EMA cosine နှင့် last-observation cosine နှစ်ခုလုံး ≥0.85၊ width/height ratio 0.67–1.50၊ row/column cosine margins နှစ်ခုလုံး ≥0.05 ဖြစ်သည်။ Hungarian assignment နှင့် unmatched dummies သုံးသည်။ Promotion အတွက် နောက်ဆုံး N observations ၏ mean score ≥0.20 နှင့် peak score ≥0.30 လိုသည်။ Frame တစ်ခုလွတ်လျှင် pending streak ကို ဖျက်ပြီး age 15 frames ကျော်လျှင်လည်း expire လုပ်သည်။</p><p>မူလ tracks နှင့် IoU ≥0.70 သို့မဟုတ် IoU ≥0.30 + appearance cosine ≥0.85 ဖြစ်သော duplicate candidates ကို veto လုပ်သည်။ New low pending starts သည် existing shadow box နှင့် IoU ≥0.30 ဖြစ်လျှင်လည်း မစပါ။ Row/column margins သည် local pool အတွင်း ambiguity checks သာ ဖြစ်ပြီး identity proof မဟုတ်ပါ။</p><p>Unmatched high-score box ကို pending က consume လုပ်မည်ဆိုလျှင် ထို frame မှာပဲ promotion-ready ဖြစ်မှ ခွင့်ပြုသည်။ မဖြစ်သေးလျှင် မူလ high-score birth flow ကို ဆက်ခွင့်ပေးသည်။ Ordinary confirmed tracks က detections ကို အရင်ရယူခွင့်ရှိသည်။ အသစ် promote ဖြစ်သော tracks များသည် နောက် frames တွင် competition ကို ပြောင်းလဲနိုင်သဖြင့် future high-stage outputs အားလုံး unchanged ဟု မဆိုပါ။</p>
<h2>၅။ Gallery နှင့် input shift</h2><p>High-born source မှ adopt လုပ်ထားပါက မူလ high-score gallery ကို ထိန်းထားသည်။ Low-born source တွင် promotion အချိန်၌ pending EMA နှင့် နောက်ဆုံး N observations ထဲမှ confidence အမြင့်ဆုံး reference ဖြင့် gallery စတင်သည်။ ထို reference သည် score 0.60 အောက် ဖြစ်နိုင်၍ frozen V31 ၏ မူလ high-gallery distribution နှင့် ကွာနိုင်သည်။ Promotion ပြီးနောက် normal high-only gallery update rule ကို ဆက်သုံးသည်။</p>
<h2>၆။ GT audit — tracking ပြီးမှ စစ်ထားခြင်း</h2><pre>'''+html.escape(json.dumps(audit['counts'],indent=2))+'''</pre><p>History label သည် unique-GT-IoU / mixed-crop operational rule ဖြစ်သည်။ Unknown ကို false ဟု မသတ်မှတ်ပါ။ Current-frame TP box ဖြစ်ခြင်းက မူလ identity ကို မှန်မှန်ထိန်းထားကြောင်း အာမမခံပါ။ Promotion-frame counts နှင့် whole-video FN/FP/IDSW change သည် နောက်ပိုင်း matching effects ကြောင့် မတူနိုင်ပါ။ Counts တွင် repeated seeds ပါဝင်သည်။</p>
<p><b>အဓိကတွေ့ရှိချက်:</b> Low3 promotion 349 ခုတွင် promotion frame မှာ evaluated TP 65 ခု၊ FP 259 ခု၊ ignored 25 ခု ရှိသည် (seed သုံးခုလုံးပေါင်း)။ Frames ဆက်တိုက်တည်ငြိမ်သည့် box ဖြစ်ရုံဖြင့် အသုံးဝင်သော person detection ဖြစ်ကြောင်း မသေချာပါ။ TP ဖြစ်သည့် box တောင် အရင်လူကို ID အသစ်ဖြင့် စမိပါက identity continuity ပျက်နိုင်သည်။ နောက်စမ်းသပ်မှုတွင် tracklet မှန်ကန်မှုကို စစ်ခြင်းနှင့် ID အသစ်မပေးမီ ရှိပြီးသား ID သို့ ပြန်ချိတ်နိုင်ခြင်းကို ခွဲစစ်သင့်သည်။ လက်ရှိ development ရလဒ်ကိုကြည့်၍ N ကိုသာ ထပ်တိုးရွေးခြင်းဖြင့် solution ရပြီဟု မဆိုသင့်ပါ။</p><h2>၇။ Tracklet ပုံဥပမာများ</h2>'''
 for e in examples:h+=f'<img src="{e["file"]}" alt="Consecutive observed boxes"><p>GT/evaluator label သည် နောက်မှ စစ်ထားခြင်းဖြစ်ပြီး online rule အတွက် မသုံးထားပါ။ ဤပုံသည် illustrative example ဖြစ်ပြီး overall performance proof မဟုတ်ပါ။</p>'
 h+='''<h2>၈။ Verification နှင့် ကန့်သတ်ချက်</h2><p>Pending module off သည် original tracker နှင့် archived epoch4 output ကို seed / scene ခြောက်ခုလုံး exact ပြန်ထုတ်သည်။ Unit tests တွင် current-frame-only output၊ 3/5 observations၊ first-miss reset၊ original ID ထိန်းခြင်း၊ confirmed priority၊ low-quality rejection နှင့် unready high candidate ကို မယူခြင်းတို့ကို စစ်ထားသည်။ YOLO / OSNet / V31 weights မပြောင်းပါ။ ဒီ test သည် lifecycle rules ဖြစ်ပြီး neural model အသစ် train လုပ်ခြင်း မဟုတ်ပါ။</p><div class="box warn">Temporal consistency ရှိခြင်းတစ်ခုတည်းဖြင့် မှန်သော person track ဖြစ်ကြောင်း မသေချာပါ။ False-positive region တစ်ခုလည်း frames များစွာ တည်ငြိမ်နိုင်သည်။ ယခု data သည် reused development ဖြစ်၍ independent confirmation မရှိသေးပါ။</div><ul><li><a href="summary.json">Full summary / per-seed constraints</a> · <a href="seed_means.csv">Seed means</a> · <a href="tracking/validation_development_half/combined_metrics.csv">Raw combined results</a> · <a href="tracking/validation_development_half/metrics.csv">Per-scene metrics</a></li><li><a href="pending_events.json">GT-free pending lifecycle events</a> · <a href="promotion_audit.json">Full post-hoc promotion labels</a> · <a href="promotion_audit.csv">Promotion label table</a> · <a href="audit_summary.json">GT audit summary</a></li><li><a href="replay_checks.json">Exact baseline parity</a> · <a href="plan.json">Locked experiment plan</a></li></ul></main></html>''';(OUT/'report_my.html').write_text(h);print(json.dumps(dict(means=means,checks=checks,selected_variant=selected),indent=2));print('REPORT COMPLETE')
if __name__=='__main__':main()
