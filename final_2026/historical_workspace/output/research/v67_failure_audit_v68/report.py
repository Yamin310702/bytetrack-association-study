import boot
from boot import c,OUT
import os,json,csv,collections,html
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mpl-v68')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

def read(p):
 with p.open() as h:return list(csv.DictReader(h))
def table(rows,cols):
 def fmt(v):return f'{v:.3f}' if isinstance(v,float) else html.escape(str(v))
 return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(label)+'</th>' for k,label in cols)+'</tr>'+''.join('<tr>'+''.join('<td>'+fmt(r[k])+'</td>' for k,label in cols)+'</tr>' for r in rows)+'</table></div>'
def main():
 p=c.verify();comp=read(OUT/'GT_comparison.csv');sw=read(OUT/'switch_events.csv');events=read(OUT/'events.csv');metrics=read(c.OUT/'tracking/external/metrics.csv');diag=read(OUT/'diagnostic_metrics.csv');dh=read(OUT/'diagnostic_CLEAR_matches.csv')
 qs=[json.loads(x) for x in (OUT/'changed_queries.jsonl').open()];seed='20261202';scene='dancetrack0012';b={(r['frame'],r['GT']) for r in sw if r['seed']==seed and r['sequence']==scene and r['method']=='E4_baseline'};a={(r['frame'],r['GT']) for r in sw if r['seed']==seed and r['sequence']==scene and r['method']=='adaptive_original_IoU'}
 ix={(r['seed'],r['sequence'],r['method'],r['frame'],r['track_id']):r for r in events};extra=[r for r in sw if r['seed']==seed and r['sequence']==scene and r['method']=='adaptive_original_IoU' and (r['frame'],r['GT']) not in b]
 for r in extra:
  e=ix[(r['seed'],r['sequence'],r['method'],r['frame'],r['track_id'])]
  for k in ['stage','gap','strict_identity','same_state_assignment_changed','source_GT','target_GT','last_native_GT','base_reward','adaptive_reward']:r[k]=e[k]
 c.write(OUT/'scene0012_seed2_additional_switches.csv',extra)
 s15=[r for r in metrics if r['sequence']=='dancetrack0015'];case=[]
 for sd in p['seeds']:
  base=next(r for r in s15 if r['variant']==f'E4_baseline_s{sd}');ad=next(r for r in s15 if r['variant']==f'adaptive_original_IoU_s{sd}')
  case.append(dict(seed=sd,base_IDF1=float(base['IDF1']),adaptive_IDF1=float(ad['IDF1']),IDF1_delta=float(ad['IDF1'])-float(base['IDF1']),IDTP_delta=int(ad['IDTP'])-int(base['IDTP']),FN_delta=int(ad['FN'])-int(base['FN']),IDSW_delta=int(ad['IDSW'])-int(base['IDSW'])))
 focused=[r for r in comp if r['sequence']=='dancetrack0015' and r['seed']==seed];g8=next(r for r in focused if r['GT']=='8');g5=next(r for r in focused if r['GT']=='5')
 interesting=[]
 for frame,stage,tracks in [(363,'low',[1]),(380,'high',[4,27]),(458,'recovery',[24]),(476,'low',[39])]:
  seq='dancetrack0015' if frame in [363,380] else 'dancetrack0012'
  for q in qs:
   if q['sequence']==seq and q['seed']==int(seed) and q['method']=='adaptive_original_IoU' and q['frame']==frame and q['stage']==stage and q['track_id'] in tracks:interesting.append(q)
 c.save(OUT/'key_decision_evidence.json',interesting)
 summary=dict(posthoc_analysis_of_frozen_V67=True,no_training_or_model_selection=True,all18_observer_replays_exact=all(r['observed_archive_exact'] for r in json.loads((OUT/'trace_checks.json').read_text())),scene0015=case,scene0015_seed2_GT8=g8,scene0015_seed2_GT5=g5,scene0012_seed2=dict(base_IDSW=len(b),adaptive_IDSW=len(a),shared_events=len(a&b),additional_events=len(a-b),avoided_events=len(b-a),additional_by_stage=dict(collections.Counter(r['stage'] for r in extra)),extra_events_in_frames458_to555=sum(458<=int(r['frame'])<=555 for r in extra),same_state_score_changed_at_extra_event=sum(r['same_state_assignment_changed']=='True' for r in extra),strict_ownership_labels=dict(collections.Counter(r['strict_identity'] for r in extra))),diagnostic_metrics=diag,scope='Two post-hoc seed2 mechanistic case studies. No causal claim for every V67 error; no new deployable policy or new independent test improvement.')
 c.save(OUT/'summary.json',summary)
 # IDTP losses by person: signed contribution to whole-sequence identity assignment.
 fig,ax=plt.subplots(figsize=(10,4.8),layout='constrained');rr=sorted(focused,key=lambda r:int(r['IDTP_delta']));vals=[int(r['IDTP_delta']) for r in rr];ax.bar(['G'+r['GT'] for r in rr],vals,color=['#bc6177' if x<0 else '#16897f' for x in vals]);ax.axhline(0,color='#3d5463');ax.margins(y=.18)
 for i,v in enumerate(vals):ax.annotate(f'{v:+}',(i,v),xytext=(0,5 if v>=0 else -15),textcoords='offset points',ha='center')
 ax.set_title('Scene0015 / seed2: most identity loss comes from G8 and G5');ax.set_ylabel('Adaptive − baseline global IDTP (person-frames)');fig.savefig(OUT/'identity_loss.png',dpi=160);plt.close(fig)
 # Identity timelines use native CLEAR matches, not an invented per-frame IDF1.
 hits=read(c.OUT/'tracking/external/CLEAR_matches.csv');fig,axes=plt.subplots(2,1,figsize=(14,7),layout='constrained');palette=plt.get_cmap('tab20')
 special={1:'#4d89bd',4:'#29944a',7:'#e7847c',27:'#9563b8',45:'#626b75',47:'#a87455',56:'#b3b62a',58:'#1cb4bf'}
 def trackcolor(t):return special.get(t,palette(t%20))
 for gt,ax in zip([8,5],axes):
  for y,method,label in [(2,'E4_baseline','E4 baseline'),(1,'adaptive_original_IoU','Frozen adaptive')]:
   r=[r for r in hits if r['sequence']=='dancetrack0015' and r['variant']==f'{method}_s{seed}' and int(r['gt_id'])==gt]
   xx=[int(v['frame']) for v in r];tt=[int(v['track_id']) for v in r];ax.scatter(xx,[y]*len(xx),c=[trackcolor(t) for t in tt],s=10,marker='|')
   counts=collections.Counter(tt)
   for tid,n in counts.items():
    ff=[f for f,t in zip(xx,tt) if t==tid]
    if n>=100:ax.text(np.median(ff),y+.12,f'T{tid}',ha='center',fontsize=9)
  rr=[r for r in dh if r['sequence']=='dancetrack0015' and r['arm']=='base_at_363_380' and int(r['GT'])==gt];xx=[int(r['frame']) for r in rr];tt=[int(r['track_id']) for r in rr];ax.scatter(xx,[0]*len(xx),c=[trackcolor(t) for t in tt],s=10,marker='|')
  for tid,n in collections.Counter(tt).items():
   if n>=100:ax.text(np.median([f for f,t in zip(xx,tt) if t==tid]),.12,f'T{tid}',ha='center',fontsize=9)
  for f in [363,380]:ax.axvline(f,color='#b57045',ls='--',alpha=.6)
  ax.set_yticks([0,1,2],['Post-hoc 2-frame diagnostic','Frozen adaptive','E4 baseline']);ax.set_title(f'GT person G{gt}: IDs remain split for hundreds of frames');ax.set_xlim(1,1203);ax.set_ylim(-.35,2.5);ax.set_xlabel('Frame (20 fps)')
 fig.suptitle('Scene0015 / seed2 · Native CLEAR identity timelines\nTrack IDs are method-local; colors denote track IDs, not true people',fontsize=13);fig.savefig(OUT/'identity_timeline.png',dpi=150);plt.close(fig)
 # Diagnostic results, explicitly separated from frozen evaluation.
 fig,axes=plt.subplots(1,2,figsize=(13,4.5),layout='constrained');r15=[r for r in diag if r['sequence']=='dancetrack0015'];r12=[r for r in diag if r['sequence']=='dancetrack0012']
 for ax,rr,key,labels in [(axes[0],r15,'IDF1',['Adaptive','Only f363','Only f380','Both frames']),(axes[1],r12,'IDSW',['Adaptive','Only f458','Only f476','Both frames'])]:
  vv=[float(r[key]) for r in rr];ax.bar(labels,vv,color=['#344f65','#80b8ad','#80b8ad','#16897f']);ax.set_ylim(0,max(vv)*1.18);ax.set_ylabel(key+(' ↑' if key=='IDF1' else ' ↓'))
  for i,v in enumerate(vv):ax.text(i,v+max(vv)*.02,f'{v:.3f}' if key=='IDF1' else f'{v:.0f}',ha='center')
  ax.set_title('0015 / seed2' if key=='IDF1' else '0012 / seed2')
 fig.suptitle('POST-HOC DIAGNOSTICS ONLY · Baseline scores at named frame(s), adaptive everywhere else\nFrames chosen after audit; these are not new independent model results',fontsize=12);fig.savefig(OUT/'diagnostics.png',dpi=160);plt.close(fig)
 # Actual images with GT and model-output boxes, scientific annotation only.
 seq='dancetrack0015';gt=np.loadtxt(c.DATA/'train'/seq/'gt/gt.txt',delimiter=',',ndmin=2)
 configs=[('E4 baseline',c.OUT/'tracking/external/MOT17/trackers'/f'E4_baseline_s{seed}'/'data'/f'{seq}.txt'),('Frozen adaptive',c.OUT/'tracking/external/MOT17/trackers'/f'adaptive_original_IoU_s{seed}'/'data'/f'{seq}.txt'),('Diagnostic: baseline only at f363',OUT/'diagnostic_tracking/base_at_363/data'/f'{seq}.txt')]
 fig,axes=plt.subplots(3,3,figsize=(14,9),layout='constrained');colors={4:'#70e5ff',8:'#ffd653'}
 for row,(label,path) in enumerate(configs):
  pred=np.loadtxt(path,delimiter=',',ndmin=2)
  for col,f in enumerate([362,363,379]):
   ax=axes[row,col];ax.imshow(Image.open(c.DATA/'train'/seq/'img1'/f'{f:08d}.jpg'))
   for g in [4,8]:
    for r in gt[(gt[:,0]==f)&(gt[:,1]==g)]:ax.add_patch(Rectangle(r[2:4],r[4],r[5],fill=False,ec=colors[g],lw=2,ls='--'));ax.text(r[2],r[3]-10,f'GT G{g}',color=colors[g],fontsize=9,bbox=dict(facecolor='black',alpha=.65,pad=1))
   tr=[1,7] if row else [3,7]
   for r in pred[(pred[:,0]==f)&np.isin(pred[:,1],tr)]:ax.add_patch(Rectangle(r[2:4],r[4],r[5],fill=False,ec='#e34e85',lw=1.4));ax.text(r[2]+4,r[3]+20,f'T{int(r[1])}',color='white',fontsize=10,bbox=dict(facecolor='#9a2550',alpha=.8,pad=1))
   ax.set_xlim(300,1050);ax.set_ylim(665,150);ax.set_title(f'{label}\nf{f}',fontsize=10);ax.axis('off')
 fig.suptitle('Actual frame evidence · dashed cyan/yellow = GT G4/G8; solid pink = tracker output\nAudit crop only; no pixels synthesized. Tracking always used the original full frames.',fontsize=12);fig.savefig(OUT/'frame_evidence.png',dpi=160);plt.close(fig)
 # Rival-score evidence is the same stage state, before updating any track.
 rival=[e for q in interesting if q['frame']==380 for e in q['edges'] if e['det_index']==4]
 for q in interesting:
  for e in q['edges']:e['track_id']=q['track_id'];e['frame']=q['frame'];e['sequence']=q['sequence']
 decrows=[dict(frame=q['frame'],stage=q['stage'],track=q['track_id'],base_det=q['base_det'],adaptive_det=q['adaptive_det'],gap=q['gap']) for q in interesting]
 rcols=[('track_id','Track'),('base_reward','Baseline reward'),('delta','Learned correction δ'),('adaptive_reward','Adaptive reward'),('alpha','α')]
 h='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V68 — V67 failure audit</title><style>body{font-family:"Myanmar Sangam MN","Noto Sans Myanmar",Arial,sans-serif;background:#eef3f5;color:#243d4c;line-height:1.95;margin:0}main{max-width:1180px;margin:auto;background:white;padding:32px}h1{font-size:30px}h2{margin-top:36px}.box{background:#e7f1f2;border-left:5px solid #16897f;padding:20px}.warn{background:#fff2df;border-color:#b98442}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:10px;border-bottom:1px solid #dce5ea;text-align:left}th{background:#edf3f7}img{width:100%;margin:18px 0}pre{background:#f0f5f7;padding:18px;white-space:pre-wrap}a{color:#087b82}</style><main><p>2026-12-14 · V68 · Post-hoc failure audit of frozen V67</p><h1>ဘယ်နေရာမှာ ID မှားသွားသလဲ — GT နဲ့ ပြန်စစ်ခြင်း</h1><div class="box"><b>အဓိကတွေ့ရှိချက်</b><p>0015 seed2 မှာ လူကိုမတွေ့တော့တာထက် <b>တွေ့နေသေးပေမယ့် ID မှားနေသော အချိန်ရှည်လာခြင်း</b> က အဓိကဖြစ်သည်။ Frame363 ရဲ့ box ရွေးချယ်မှုတစ်ခုက နောက် prediction/gallery history ကို ပြောင်းစေပြီး G8 ရဲ့ ID ကို ရာနှင့်ချီသော frames အတွင်း ခွဲသွားစေသည်။ Frame380 မှာတော့ လူတစ်ယောက်ရဲ့ box တစ်ခုအတွက် track နှစ်ခု ပြိုင်နေရာ learned correction က အနိုင်ရ track ကို ပြောင်းလိုက်သည်။</p><p>0012 seed2 ၏ IDSW တိုးမှုတွင် crowd အတွင်း ပြန်လှန်ချိတ်ခြင်းနှင့် ယခင်ဆက်စပ်မှု၏ နောက်ဆက်တွဲအမှားများ ပါဝင်သည်။ Event အားလုံးကို confident GT pair label ပေး၍ မရပါ။</p></div>
<h2>၁။ 0015 တစ်ခုလုံး မကောင်းခြင်းလား?</h2>'''+table(case,[('seed','Seed'),('base_IDF1','Baseline IDF1'),('adaptive_IDF1','Adaptive IDF1'),('IDF1_delta','Δ IDF1'),('IDTP_delta','Δ IDTP'),('FN_delta','Δ FN'),('IDSW_delta','Δ IDSW')])+'''<p>Seed1/2 မှာ IDF1 ကျပြီး seed3 မှာ တက်သည်။ ဒါကြောင့် scene တစ်ခုလုံးကို အမြဲမအောင်မြင်ဟု မဆိုပါ။ Seed2 မှာ FN19 ခုပိုသော်လည်း global IDTP836 ခုပျောက်သည်။ Detection output count သည် baseline/adaptive နှစ်ခုလုံး10626 ဖြစ်သည်။ IDSW44→43 လျော့သော်လည်း IDF1 67.291→59.458 ကျသည်။ IDSW သည် switch အကြိမ်ရေ၊ IDF1 သည် sequence တစ်လျှောက် identity consistency ကိုပါ ကြည့်သောကြောင့် ဖြစ်သည်။</p>
<h2>၂။ ဘယ်လူတွေမှာ အများဆုံးကျသလဲ?</h2>'''+table([g8,g5],[('GT','GT person'),('GT_boxes','GT person-boxes'),('base_IDTP','Baseline IDTP'),('adaptive_IDTP','Adaptive IDTP'),('IDTP_delta','Δ IDTP'),('base_CLEAR_TP','Baseline detected matches'),('adaptive_CLEAR_TP','Adaptive detected matches'),('base_IDSW','Baseline IDSW'),('adaptive_IDSW','Adaptive IDSW')])+'''<p>G8 သည် နှစ်ဖက်စလုံးမှာ CLEAR matched1180 frames ရှိနေသေးသည်။ သို့သော် တစ်ခုတည်းသော global assigned ID နဲ့ တိုက်ဆိုင်မှု947→395 ကျသည်။ G5 ကလည်း detected matches1118→1116 သာပြောင်းပေမယ့် identity760→409 ကျသည်။ လူနှစ်ယောက်၏ IDTP loss552+351=903 ကို အခြားလူများ၏ net gain67 က တချို့ပြန်ဖြည့်ပြီး whole-scene loss836 ဖြစ်သည်။ Global IDTP သည် one-to-one whole-sequence assignment ဖြစ်ပြီး တစ် frame ချင်း CLEAR TP နဲ့ မတူပါ။</p><img src="identity_loss.png" alt="Per-GT identity loss"><img src="identity_timeline.png" alt="Native GT identity timelines">
<h2>၃။ Frame363 — ချက်ချင်း IDSW မဖြစ်သော်လည်း နောက်ပိုင်းကို ပြောင်းစေခြင်း</h2><p>Adaptive trajectory ထဲက T1 အတွက် low stage မှာ ရွေးချယ်ခွင့်ရ box နှစ်ခု ရှိသည်။ Baseline scorer က det12 ကို3.273၊ det9 ကို3.015 ပေးသည်။ Learned correction ထည့်ပြီးနောက် det12=2.866၊ det9=3.104 ဖြစ်သွား၍ အနိုင်ရ box ပြောင်းသည်။ ဒီ boxes နှစ်ခုလုံးကို strict GT owner rule က ရှင်းလင်းသော person label မပေးနိုင်သဖြင့် frame363 မှာ wrong-person ဟု တန်းမသတ်မှတ်ပါ။</p><pre>Same pre-update state at frame363:
Baseline: det12 3.273 > det9 3.015
Adaptive: det12 2.866 < det9 3.104
                 ↓
Different observed box → different Kalman update / track history
                 ↓
Later high-stage observations / appearance gallery can differ
                 ↓
At f379: adaptive G8 moves T7→T1; T7 is matched to G4
G8 stays on T1 through f813, apart from unmatched frames.</pre><p>Frame363 တစ်ခုမှာပဲ baseline scorer ပြန်သုံးပြီး ကျန်အားလုံး adaptive ဆက်သုံးရာ whole-scene IDTP6346→6740 (+394) ဖြစ်သည်။ G8 global IDTP395→801 (+406)၊ အခြားလူများ net−12 ဖြစ်သည်။ ဒါက frame363 ဆုံးဖြတ်ချက်၏ downstream impact ကို ခိုင်မာစေသည်။ Kalman state နဲ့ gallery contribution ဘယ်ဟာတစ်ခုတည်းက အဓိကလဲဆိုတာကို သီးခြား state intervention မလုပ်ထားသဖြင့် မခွဲပြောပါ။</p><img src="frame_evidence.png" alt="Actual images and GT/tracker annotations">
<h2>၄။ Frame380 — box တစ်ခုအတွက် track နှစ်ခု ပြိုင်ခြင်း</h2><p>G5 ရဲ့ det4 ကို T4 နဲ့ T27 နှစ်ခုလုံး မူလ IoU gate က ခွင့်ပြုထားသည်။ T4 က missing-gap11၊ T27 က gap0 ဖြစ်သည်။ High-stage matching သည် retained confirmed tracks ကို သုံးသောကြောင့် gap11 track ပါဝင်နိုင်သည်။ K4 သည် low-score recovery rule ဖြစ်ပြီး high-stage maximum gap မဟုတ်ပါ။</p>'''+table(rival,rcols)+'''<p>Baseline reward တွင် T4 က အနည်းငယ်သာ အသာရသည်။ Adaptive correction က T27 ကို ပိုတိုးပေးသဖြင့် Hungarian assignment က T27 ကိုရွေးပြီး T4 မချိတ်တော့ပါ။ No-match correction သည် query/track တစ်ခုစီ မတူသောကြောင့် candidate rank သာမက <b>track နှစ်ခုအကြား ပြိုင်ဆိုင်မှု</b> ကိုလည်း ပြောင်းနိုင်သည်။</p><pre>Baseline competition: T4 4.035 > T27 3.984
Adaptive competition: T4 4.134 < T27 4.352
Same box / same candidate gate / same pre-update state
Only learned scores differ.</pre><p>Frame380 တစ်ခုမှာပဲ baseline score ပြန်သုံးရာ G5 ၏ global assigned T4 ကို ပြန်ထိန်းနိုင်ပြီး G5 IDTP409→759 ဖြစ်သည်။ Whole-scene IDTP က348 တက်သည်။ နောက်ပိုင်းမှာ track ပြန်ပြောင်းမှု ရှိနေသေးလို့ ပြဿနာအားလုံး ဖြေရှင်းပြီးဟု မဆိုပါ။ α≈0.96 ဆိုသည် motion correctness probability မဟုတ်ပါ။ ဤ architecture မှာ motion/appearance <b>residual corrections</b> ကို ရောသော coefficient ဖြစ်သည်။</p>
<h2>၅။ Frame နှစ်ခုရဲ့ downstream impact ကို စစ်ခြင်း</h2>'''+table([r for r in diag if r['sequence']=='dancetrack0015'],[('arm','Post-hoc diagnostic'),('IDF1','IDF1'),('HOTA','HOTA'),('IDTP','IDTP'),('FN','FN'),('IDSW','IDSW')])+'''<p>Frame363+380 ကို ပြင်ရာ IDTP742 ပြန်ရသည်။ မူလ baseline နှင့် deficit836 ထဲမှ88.8% အထိ ပြန်ရသော်လည်း၊ ရွေးထားသော frames ကို GT/results ကြည့်ပြီး သတ်မှတ်ထားသည့် <b>post-hoc causal diagnostic</b> သာဖြစ်သည်။ New deployable model၊ independent improvement သို့မဟုတ် automatically fix လုပ်နိုင်သော rule မဟုတ်ပါ။ Frozen V67 result ကို ပြန်အစားမထိုးထားပါ။</p><img src="diagnostics.png" alt="Post-hoc interventions">
<h2>၆။ Seed2 IDSW တိုးတာ — အဓိက0012 မှာ</h2><pre>0008: −5 IDSW
0012: +10 IDSW (196 → 206)
0015: −1 IDSW
Combined: +4 IDSW

0012 event comparison by (GT person, frame):
Shared:168 | Adaptive-only:38 | Baseline-only:28
Net:38 − 28 = +10</pre><p>“အသစ်ဖြစ်တဲ့ switch10 ခုသာ” ဟုမပြောရပါ။ 38 ခု ထပ်ဖြစ်ပြီး 28 ခု ရှောင်နိုင်ခဲ့ခြင်း ဖြစ်သည်။ Extra38 ခုထဲ23 ခုက frame458–555 မှာ စုနေသည်။ Stage အလိုက် high15၊ low12၊ recovery7၊ confirmation4 ဖြစ်သည်။ ဒါကြောင့် gap recovery တစ်ခုတည်းရဲ့ ပြဿနာ မဟုတ်ပါ။</p><p>Extra38 events ထဲမှာ actual stage state ပေါ် baseline/adaptive scorers ကို ပြောင်းသုံးရုံဖြင့် ထို frame ရဲ့ assignment ပြောင်းသည့် events က2 ခုသာ ဖြစ်သည်။ ကျန်အများစုသည် ယခင် track state၊ eligibility၊ stage order နှင့် evaluator continuity ကြောင့် ဖြစ်နိုင်သော downstream differences ဖြစ်ပြီး model က ထို frame တစ်ခုတည်းမှာ candidate မှားရွေးသည်ဟု တိုက်ရိုက် မစွပ်စွဲပါ။ Strict recent-history/gallery GT labels အရ37 ခု uncertain၊1 ခု same-person ဖြစ်သည်။ Crowded/overlapping detections ကို label မရှင်းလင်းသည့်အခါ hard-negative အဖြစ် အတင်းမထည့်သင့်ပါ။</p><p>Frame458 recovery decision ကို baseline ပြန်သုံးရာ IDSW206→205၊ frame476 low decision ကို ပြန်သုံးရာ206→204၊ နှစ်ခုလုံး203 ဖြစ်သည်။ IDTP3758 နှင့် IDF1 32.155 မပြောင်းပါ။ ဤ events တွေက ရေတို ID အပြန်အလှန်ပြောင်းမှုအချို့ကို ဖြစ်စေသော်လည်း whole-sequence identity assignment ကို မပြောင်းလောက်ကြောင်း ပြသည်။ Extra10 အားလုံး၏ causal explanation မရသေးပါ။</p>
<h2>၇။ တွေ့ရှိချက်၊ ဖြစ်နိုင်သည့်အကြောင်းရင်းနှင့် နောက်လုပ်ရမည့်အလုပ်</h2><ul><li><b>သက်သေရှိ:</b> Small learned residual က close-score candidate/track competition ကို ပြောင်းနိုင်သည်။ Ambiguous low-stage box တစ်ခု ပြောင်းခြင်းက ရာနှင့်ချီသော နောက် frames ကို သက်ရောက်နိုင်သည်။</li><li><b>သက်သေရှိ:</b> 0015 seed2 ရဲ့ identity loss က detector recall ကျခြင်းတစ်ခုတည်းကြောင့် မဟုတ်ပါ။ Detection/OSNet cache တူသည်၊ output count တူသည်၊ G8/G5 တွင် detection matches နီးပါးတူသော်လည်း IDTP အများကြီးကျသည်။</li><li><b>မသက်သေပြရသေး:</b> Overfitting၊ DanceTrack domain shift၊ hard examples မလုံလောက်ခြင်းထဲက ဘယ်တစ်ခုက root training cause အဓိကလဲ။ ဤ audit တစ်ခုတည်းဖြင့် မခွဲနိုင်ပါ။</li><li><b>Architecture limitation:</b> Training သည် per-query candidate/no-match cross entropy ဖြစ်ပြီး full multi-track Hungarian competition သို့မဟုတ် long-term identity loss ကို တိုက်ရိုက် optimize မလုပ်ပါ။ Frame380 rival failure နှင့် ဆီလျော်သော mismatch ဖြစ်သော်လည်း rival-aware loss က အမှန်တကယ် ကောင်းမည်ဟု ဤ audit က မသက်သေပြသေးပါ။</li><li><b>နောက်စမ်းသင့်:</b> Development/training scenes ထဲမှာ shared-detection rival groups၊ duplicate/ambiguous crops နှင့် downstream ID split examples ကို ရှာပါ။ Row ranking သာမက track rivalry/no-match calibration ကို သီးခြား validate လုပ်ပါ။ Residual magnitude control နှင့် gallery update protection ကို တစ်ခုချင်း ablation လုပ်နိုင်သည်။</li><li><b>Evaluation:</b> V67 clips တွေကို ယခု failure analysis အတွက် ကြည့်ပြီးသားဖြစ်သည်။ ဒီ findings နဲ့ model/rules ပြင်ပြီးနောက် ၎င်း clips တွေကို untouched independent test ဟု ဆက်မခေါ်ပါနှင့်။</li></ul>
<div class="box"><b>Professor ကို ပြောနိုင်သည့် အနှစ်ချုပ်</b><p>“Frozen external-sequence test မှာ adaptive model က တည်ငြိမ်စွာ မတိုးတက်ခဲ့ပါဘူး။ GT နဲ့ ပြန်စစ်ရာ 0015 seed2 ရဲ့ loss အများစုက လူနှစ်ယောက်ရဲ့ ID ရာနှင့်ချီသော frames မှာ ခွဲသွားတာကြောင့် ဖြစ်ပါတယ်။ Frame363 ရဲ့ ambiguous box choice နဲ့ frame380 ရဲ့ track rivalry ကို သီးခြား intervention လုပ်ရာ IDF1 59.458 က66.411 ပြန်တက်ပါတယ်။ ဒါက failure mechanism evidence ဖြစ်ပြီး new model result မဟုတ်ပါဘူး။ နောက် training မှာ multi-track competition နဲ့ downstream continuity ကို development data ပေါ်မှာ ပိုစစ်သင့်ပါတယ်။”</p></div>
<h2>၈။ Verification နှင့် files</h2><p>All18 observed replays သည် archived V67 output နဲ့ byte-exact တူသည်။ Full-sequence global IDTP assignment18 ခုကို native metrics နဲ့ စစ်ထားသည်။ Diagnostic controls2 ခုသည် frozen adaptive output နဲ့ exact တူပြီး intervention မတိုင်မီ outputs လည်း exact တူသည်။ Original frozen model/code hashes မပြောင်းပါ။ GT သည် observation/evaluation အတွက်သာ ဖြစ်ပြီး runtime matching decision မဝင်ပါ။</p><ul><li><a href="summary.json">Audit summary</a> · <a href="GT_comparison.csv">Every person / scene / seed comparison</a> · <a href="global_pairs.csv">Global overlap pair counts</a></li><li><a href="scene0012_seed2_additional_switches.csv">All38 additional switches</a> · <a href="switch_events.csv">All switch events</a> · <a href="CLEAR_segments.csv">Identity segments</a></li><li><a href="key_decision_evidence.json">Exact score/features for key decisions</a> · <a href="diagnostic_metrics.csv">Post-hoc diagnostic metrics</a> · <a href="diagnostic_GT_IDTP.csv">Diagnostic per-person IDTP</a></li><li><a href="trace_checks.json">18 exact-output replay checks</a> · <a href="identity_checks.json">18 identity assignment checks</a> · <a href="intervention_checks.json">Diagnostic control checks</a></li><li><a href="../../frozen_sequence_holdout_v67/results/report_my.html">Unchanged frozen V67 report</a></li></ul></main></html>'''
 (OUT/'report_my.html').write_text(h);print('REPORT COMPLETE',flush=True)
if __name__=='__main__':main()
