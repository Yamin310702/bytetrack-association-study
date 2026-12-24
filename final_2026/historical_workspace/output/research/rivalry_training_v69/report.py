import common as c
import os,json,csv,statistics,html,collections
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mpl-v69')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
KEYS=['IDF1','HOTA','FP','FN','IDSW','Frag'];ARMS=['E4_baseline','V66_frozen','row_control','rival_ambiguous'];NAMES=['E4 baseline','V66 frozen adaptive','New data + row loss','New data + rivalry / ambiguity']
def read(p):
 with p.open() as h:return list(csv.DictReader(h))
def table(rr,cols):
 def fmt(v):return f'{v:,.4f}' if isinstance(v,float) else html.escape(str(v))
 return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(label)+'</th>' for k,label in cols)+'</tr>'+''.join('<tr>'+''.join('<td>'+fmt(r[k])+'</td>' for k,label in cols)+'</tr>' for r in rr)+'</table></div>'
def main():
 p=c.verify();rows=read(c.OUT/'tracking/validation_development_half/metrics.csv');combined=[r for r in rows if r['sequence']=='COMBINED_SEQ'];means=[];deltas=[];goals={};train=[]
 for arm,name in zip(ARMS,NAMES):
  rr=[r for r in combined if r['variant'].startswith(arm+'_s')];assert len(rr)==3;means.append(dict(arm=arm,name=name,**{k:statistics.mean(float(r[k]) for r in rr) for k in KEYS}))
 for arm in p['arms']:
  for seed in p['seeds']:train.append(json.loads((c.OUT/'models'/arm/f's{seed}'/'summary.json').read_text()))
 for arm in ['row_control','rival_ambiguous']:
  for reference in ['E4_baseline','V66_frozen']:
   dd=[]
   for seed in p['seeds']:
    a=next(r for r in combined if r['variant']==f'{arm}_s{seed}');b=next(r for r in combined if r['variant']==f'{reference}_s{seed}');r=dict(arm=arm,reference=reference,seed=seed,**{k:float(a[k])-float(b[k]) for k in KEYS});dd.append(r);deltas.append(r)
   core=statistics.mean(r['FN'] for r in dd)<0 and all(r['FN']<=0 and r['IDSW']<=0 for r in dd);quality=core and all(r['IDF1']>=-1e-9 and r['HOTA']>=-1e-9 for r in dd);goals[arm+'_vs_'+reference]=dict(core_FN_IDSW_goal=core,full_quality_goal=quality,mean_delta={k:statistics.mean(r[k] for r in dd) for k in KEYS})
 stats=json.loads((c.OUT/'collection_stats.json').read_text());summary=dict(means=means,paired_seed_deltas=deltas,goals=goals,training=train,collection=stats,scope='Previously used MOT17-09/13 development windows only. Training/selection04/05/11 prefix/suffix. No V67 scenes loaded for collection/training/selection/evaluation. Two added loss terms are bundled, not isolated individually. No new independent-test claim.',no_detector_or_OSNet_update=True,full_end_to_end_assignment_training=False)
 c.save(c.OUT/'summary.json',summary);c.write(c.OUT/'means.csv',means);c.write(c.OUT/'paired_seed_deltas.csv',deltas)
 fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained');colors=['#455c70','#7d91ad','#e3ad69','#188b80'];short=['E4','V66','Row only','Rival + ambig']
 for ax,k in zip(axes.flat,KEYS):
  v=[r[k] for r in means];ax.bar(short,v,color=colors);ax.set_title(k+(' ↑' if k in ['IDF1','HOTA'] else ' ↓'));ax.set_ylim(0,max(max(v),1)*1.2);ax.spines[['top','right']].set_visible(False)
  for i,x in enumerate(v):ax.text(i,x+max(max(v),1)*.02,f'{x:.3f}' if k in ['IDF1','HOTA'] else f'{x:,.1f}',ha='center',fontsize=9)
 fig.suptitle('V69 · Training-scene rivalry / ambiguous-box experiment\nMOT17-09/13 reused development comparison · Three paired seeds · Same E4 detections / original IoU gate',fontsize=13);fig.savefig(c.OUT/'comparison.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
 for seed,ax in zip(p['seeds'],axes):
  for arm,color in [('row_control','#d89947'),('rival_ambiguous','#16887f')]:
   rr=read(c.OUT/'models'/arm/f's{seed}'/'epochs.csv');ax.plot([int(r['epoch']) for r in rr],[float(r['selection_objective']) for r in rr],label=arm,color=color);s=next(r for r in train if r['seed']==seed and r['arm']==arm);ax.scatter(s['best_epoch'],s['best']['selection_objective'],color=color,s=45)
  ax.set_title(f'Seed {seed}');ax.set_xlabel('Additional epoch');ax.set_ylabel('Predeclared selection loss ↓');ax.legend(fontsize=8)
 fig.suptitle('Checkpoint selection uses only04/05/11 validation losses; epoch0 is eligible',fontsize=13);fig.savefig(c.OUT/'training.png',dpi=160);plt.close(fig)
 cstats=[]
 for phase in ['train','selection']:cstats.append(dict(phase=phase,groups=stats[phase+'_groups'],rival_columns=stats[phase+'_rival_columns'],ambiguous_edges=stats[phase+'_ambiguous_edges'],known_negative_edges=stats[phase+'_known_negative_edges'],unknown_edges=stats[phase+'_unknown_edges']))
 trows=[dict(seed=r['seed'],arm=r['arm'],epoch=r['best_epoch'],updates=r['updates'],selected_changed=r['selected_weights_changed'],before=r['initial']['selection_objective'],after=r['best']['selection_objective'],rival_before=r['initial']['rival_column_macroCE'],rival_after=r['best']['rival_column_macroCE']) for r in train]
 verdict='Candidate သည် E4 နှင့် V66 နှစ်ခုလုံးနှိုင်းရာ joint/full-quality goal ကို ဖြတ်သည်။ သို့သော် development comparison ဖြစ်၍ independent generalization ကို မသက်သေပြသေးပါ။' if all(goals['rival_ambiguous_vs_'+ref]['full_quality_goal'] for ref in ['E4_baseline','V66_frozen']) else 'Candidate သည် E4 နှင့် V66 နှစ်ခုလုံးအပေါ် predeclared full-quality goal ကို မပြည့်မီပါ။ Metric တစ်ခုတည်းကောင်းခြင်း သို့မဟုတ် seed တစ်ခုကောင်းခြင်းကို final success ဟု မသတ်မှတ်ပါ။'
 h='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V69 — Rivalry training</title><style>body{font-family:"Myanmar Sangam MN","Noto Sans Myanmar",Arial,sans-serif;line-height:1.95;background:#edf3f5;color:#253e4d;margin:0}main{max-width:1200px;background:white;margin:auto;padding:32px}h2{margin-top:36px}.box{padding:20px;border-left:5px solid #16887f;background:#e7f3f0}.warn{background:#fff2df;border-color:#bb8b47}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px;border-bottom:1px solid #dce5e9;text-align:left}th{background:#edf3f7}img{width:100%;margin:18px 0}pre{white-space:pre-wrap;padding:18px;background:#f1f5f8}a{color:#087e84}</style><main><p>2026-12-14 · V69 · Training + controlled development comparison</p><h1>Track rivalry နှင့် ambiguous box examples ဖြင့် ပြန်လေ့ကျင့်ခြင်း</h1><div class="box"><p>'''+verdict+'''</p><p>V67 DanceTrack0008/0012/0015 ကို data collection၊ training၊ checkpoint selection သို့မဟုတ် ဤ comparison အတွက် မဖတ်ထားပါ။ V67 failure audit က research idea ကို ပေးခဲ့သော်လည်း ၎င်း scenes နဲ့ tuning မလုပ်ထားပါ။</p></div>
<h2>၁။ ဘာတွေကို အသစ်လုပ်သလဲ?</h2><p>အရင် model က “track တစ်ခုအတွက် ဘယ် box ကိုရွေးမလဲ?” ကို row loss နဲ့ လေ့ကျင့်ခဲ့သည်။ ဒီတစ်ကြိမ်မှာ “box တစ်ခုအတွက် ဘယ် track ကိုရွေးမလဲ?” ဆိုသော column rivalry loss ကို ထပ်ထည့်သည်။ GT owner မရှင်းလင်းသော box နှင့် duplicate/close-margin candidates များတွင် learned residual အလွန်ကြီးမသွားရန် regularization ထည့်သည်။ Inference မှာ GT သို့မဟုတ် ambiguous GT labels မသုံးပါ။</p><pre>Frozen E4 YOLO + OSNet → same boxes/features
                 ↓
Own Kalman prediction + ORIGINAL IoU/K4 eligibility
                 ↓
Frozen V31 anchor + V66 adaptive residual heads (596 trainable parameters)
                 ↓
Candidate/no-match rewards → own Hungarian → same lifecycle

Training only:
  row loss: one track → correct candidate box / no-match
  column loss: one candidate box → correct track(s) / no-match
  ambiguous regularizer: discourage |residual δ| > 0.25
  loss.backward() → gradients → AdamW updates to residual heads

Detector / OSNet / V31 / scalers / Kalman / IoU gate stay frozen</pre><p>Column loss သည် differentiable surrogate ဖြစ်သည်။ Hungarian နှင့် lifecycle ကို ဖြတ်၍ end-to-end backpropagation လုပ်ခြင်း မဟုတ်ပါ။ α သည် residual corrections ကို ရောသော coefficient ဖြစ်ပြီး calibrated identity probability မဟုတ်ပါ။</p>
<h2>၂။ Examples ဘယ်ကစုသလဲ?</h2><p>04/05/11 scenes ၏ cached Epoch4 detections ကို frozen V31 နှင့် frozen V66 နှစ်ခုလုံးဖြင့် replay လုပ်၍ runtime တွင် အမှန်တကယ်ရသော candidate groups ကို စုထားသည်။ Seeds သုံးခုပါသည်။ Prefix frames ကို training၊ suffix frames ကို validation အဖြစ်ထားသည်။ Cutoffs:04=525၊05=418၊11=450 ဖြစ်သည်။ GT သည် observer/offline label အတွက်သာ ဖြစ်သည်။</p>'''+table(cstats,[('phase','Split'),('groups','Stage groups'),('rival_columns','Labeled rival columns'),('ambiguous_edges','Ambiguous edges'),('known_negative_edges','Known negative row edges'),('unknown_edges','Unknown row-label edges')])+'''<p>Counts သည် dedup/cap ပြီး retained data ဖြစ်သည်။ Edge၊ column၊ group တို့သည် unit မတူကြပါ။ Unknown edges ကို hard negatives အဖြစ် မသုံးပါ။ Recent2+gallery သို့မဟုတ် historical2high+gallery ဖြင့် source identity ကို operationally သတ်မှတ်သည်။ GT ကို လုံးဝမရှင်းလင်းသော crowd cases အားလုံးကို labeled rivals ဟု မပြောနိုင်ပါ။</p><p>Legacy+V66 training queries22,910 ခုကိုလည်း ထိန်းထားသည်။ Full group ကို ထိန်းခြင်းကြောင့် တကယ့် track rivalry context မပျက်ပါ။ တူညီသော features/labels ကို dedup လုပ်ပြီး scene/generator/stage/rival-kind/5-frame block အလိုက် cap ထားသည်။ Validation သည် temporal split ဖြစ်ပြီး identity-disjoint split မဟုတ်ပါ။</p>
<h2>၃။ Fair comparison ဘယ်လိုလုပ်သလဲ?</h2><ul><li><b>E4 baseline:</b> မူလ frozen own tracker + V31 ranker။</li><li><b>V66 frozen:</b> ယခင် adaptive checkpoint ကို မပြောင်းဘဲ reference ထားသည်။</li><li><b>Row control:</b> တူညီသော new data ကို သုံး၍ row loss နဲ့ ဆက် train လုပ်သည်။</li><li><b>Rival + ambiguous:</b> တူညီသော data/order/updates ထဲမှာ column loss နဲ့ ambiguous regularization ကို ထပ်ထည့်သည်။</li></ul><p>Arms နှစ်ခုလုံး V66 checkpoint တူတူမှ စသည်။ Additional16epochs၊ learning rate0.0001၊ batch128၊ AdamW၊ gradient clipping5 ဖြစ်သည်။ Epoch တစ်ခုစီ legacy queries အားလုံးကို တစ်ကြိမ်သုံးပြီး new groups ကို deterministic rotating stream မှ batch တစ်ခု4 groups ယူသည်။ New groups အားလုံး epoch တစ်ခုစီပါသည်ဟု မဆိုပါ။</p><pre>L_control = L_legacy-row + 0.5 L_new-row + 0.01 L_anchor
L_candidate = L_control + 0.25 L_rival-column
                            + 0.1 mean[ReLU(|δ| − 0.25)² on ambiguous edges]

Known column label: 1 for a track anchored to the target's GT, 0 for known other GT
Unknown sources/targets: masked, never hard negatives
Multiple eligible tracks of the same GT: multi-positive numerator
Column no-match alternative: fixed logit0

Common validation objective (both trained arms, epoch0 included):
0.4 legacy scene-macroCE + 0.3 new-row scene-macroCE + 0.3 rivalry scene-macroCE</pre><p>Rival loss နှင့် ambiguity penalty နှစ်ခုကို bundled candidate အဖြစ် စမ်းထားခြင်းဖြစ်သည်။ တစ်ခုချင်း၏ individual contribution ကို ဤ comparison တစ်ခုတည်းက မခွဲနိုင်ပါ။ Rival labels ရှိသော validation scenes ကိုသာ column macro-average တွင် ထည့်သည်။ 09/13 metrics ကို checkpoint ရွေးရန် မသုံးပါ။</p>
<h2>၄။ တကယ် backpropagation ဖြင့် train ဖြစ်သလား?</h2>'''+table(trows,[('seed','Seed'),('arm','Arm'),('epoch','Selected epoch'),('updates','Updates'),('selected_changed','Selected weights changed'),('before','Initial objective'),('after','Selected objective'),('rival_before','Initial rival CE'),('rival_after','Selected rival CE')])+'''<p>Selected epoch0 ဆိုလျှင် training ကို run ခဲ့သော်လည်း validation က ယခင် frozen checkpoint ကိုပဲ ရွေးခြင်း ဖြစ်သည်။ Gradient ရှိခြင်း၊ executed weights ပြောင်းခြင်းနှင့် selected weights ပြောင်းခြင်းကို သီးခြား စစ်ထားသည်။</p><img src="training.png" alt="Training selection objectives">
<h2>၅။ Tracking comparison ရလဒ်</h2>'''+table(means,[('name','Method')]+[(k,k) for k in KEYS])+'''<img src="comparison.png" alt="All method metrics"><p>Seed သုံးခုစီ၏ native combined-sequence metrics ကို ပျမ်းမျှထားသည်။ Counts တွေသည် person-frames/events ဖြစ်ပြီး unique လူအရေအတွက် မဟုတ်ပါ။ HOTA/IDF1 ကို frame-chunk averages မယူထားပါ။</p>
<h2>၆။ Seed အားလုံး၊ comparison နှစ်ခုလုံး</h2>'''+table(deltas,[('arm','New arm'),('reference','Reference'),('seed','Seed')]+[(k,'Δ '+k) for k in KEYS])+'''<p>Count metrics အတွက် negative က ကောင်းခြင်း၊ IDF1/HOTA အတွက် positive က ကောင်းခြင်း ဖြစ်သည်။ Best seed ကိုသာ ရွေးမပြထားပါ။</p><pre>'''+html.escape(json.dumps(goals,indent=2))+'''</pre>
<h2>၇။ Scene တစ်ခုစီ၏ actual results</h2>'''+table([r for r in rows if r['sequence']!='COMBINED_SEQ'],[('sequence','Scene'),('variant','Method/seed')]+[(k,k) for k in KEYS])+'''
<h2>၈။ ဘာကိုကောက်ချက်ချနိုင်သလဲ?</h2><p>Training loss သို့မဟုတ် rivalry CE ကျခြင်းသည် tracking IDF1/HOTA တိုးကြောင်း အာမမခံပါ။ Runtime တွင် မတူသော decisions က Kalman/gallery/lifecycle state ကို ဆက်ပြောင်းနိုင်သည်။ ဤ training သည် frozen old-policy rollouts မှ offline groups သုံးခြင်းဖြစ်၍ new-policy downstream distribution ကို အပြည့်မဖုံးနိုင်ပါ။ Residual shrinkage ကြောင့် uncertainty သက်သာနိုင်သလို မှန်သော learned corrections ကိုပါ လျော့နိုင်သည်။ Actual table နှင့် per-seed deltas ကိုကြည့်ပြီး joint goal ပြည့်မပြည့် ဆုံးဖြတ်ရပါမည်။</p><div class="box warn"><p>09/13 သည် ယခင်သုံးဖူးပြီးသော development windows ဖြစ်သည်။ Independent external generalization result အသစ် မဟုတ်ပါ။ V67 scenes ကို training/tuning မသုံးသော်လည်း ထို scenes ၏ failure analysis မှ research direction ကို ရရှိထားပြီးဖြစ်သည်။ နောက်ဆုံး independent test အသစ်ကို သီးခြားသတ်မှတ်ရပါမည်။ Confidence intervals မတွက်ထားပါ။</p></div>
<h2>၉။ Artifacts နှင့် verification</h2><ul><li><a href="summary.json">Full summary</a> · <a href="means.csv">Mean metrics</a> · <a href="paired_seed_deltas.csv">All paired deltas</a></li><li><a href="plan.json">Precollection frozen plan</a> · <a href="freeze_lock.json">Plan lock</a> · <a href="collection_stats.json">Example counts</a></li><li><a href="train_metadata.json">Training example metadata</a> · <a href="selection_metadata.json">Validation example metadata</a> · <a href="collection_checks.json">Observer parity checks</a></li><li><a href="loss_tests.json">Loss/gradient tests</a> · <a href="replay_checks.json">Runtime/reference parity</a> · <a href="tracking/validation_development_half/independent_identity.csv">Independent global IDTP checks</a></li></ul></main></html>''';(c.OUT/'report_my.html').write_text(h);print(json.dumps(summary,indent=2));print('REPORT COMPLETE',flush=True)
if __name__=='__main__':main()
