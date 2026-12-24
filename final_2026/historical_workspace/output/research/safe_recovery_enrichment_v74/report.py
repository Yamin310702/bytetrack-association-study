import common as c
import os,json,csv,pickle,collections,statistics,html
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mpl-v73')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ARMS=['V71','safe_only','anti_handoff'];KEYS=['IDF1','HOTA','FP','FN','IDSW','Frag']
def read(p):
 with p.open() as h:return list(csv.DictReader(h))
def table(rr,cols):
 def fmt(v):return f'{v:,.4f}' if isinstance(v,float) else html.escape(str(v))
 return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(label)+'</th>' for k,label in cols)+'</tr>'+''.join('<tr>'+''.join('<td>'+fmt(r[k])+'</td>' for k,label in cols)+'</tr>' for r in rr)+'</table></div>'
def main():
 p=c.verify();enrichment=json.loads((c.OUT/'extra_collection_stats.json').read_text());labels=[r for seed in p['seeds'] for r in json.loads((c.OUT/f'labels_s{seed}.json').read_text())];stats=[]
 for phase in ['train','selection']:
  rr=[r for r in labels if r['phase']==phase];stats.append(dict(phase=phase,total=len(rr),safe=sum(r['safe_label']==1 for r in rr),unsafe=sum(r['safe_label']==0 for r in rr),safe_unknown=sum(r['safe_label']<0 for r in rr),identity_risk=sum(r['risk_label']==1 for r in rr),risk_unknown=sum(r['risk_label']<0 for r in rr)))
 train=[json.loads((c.OUT/'models'/f's{seed}'/'summary.json').read_text()) for seed in p['seeds']];metrics=read(c.OUT/'tracking/validation_development_half/metrics.csv');combined=[r for r in metrics if r['sequence']=='COMBINED_SEQ'];means=[];deltas=[];goals={}
 for arm in ARMS:
  rr=[r for r in combined if r['variant'].startswith(arm+'_s')];assert len(rr)==3;means.append(dict(arm=arm,**{k:statistics.mean(float(r[k]) for r in rr) for k in KEYS}))
 for arm in ARMS[1:]:
  dd=[]
  for seed in p['seeds']:
   a=next(r for r in combined if r['variant']==f'{arm}_s{seed}');b=next(r for r in combined if r['variant']==f'V71_s{seed}');d=dict(arm=arm,seed=seed,**{k:float(a[k])-float(b[k]) for k in KEYS});dd.append(d);deltas.append(d)
  requested=statistics.mean(r['FN'] for r in dd)<0 and all(r['IDSW']<=0 for r in dd);quality=requested and all(r['FN']<=0 and r['IDF1']>=-1e-9 and r['HOTA']>=-1e-9 and r['FP']<=0 and r['Frag']<=0 for r in dd);goals[arm]=dict(mean_FN_lower_each_seed_IDSW_not_higher=requested,all_seed_full_quality=quality)
 actions=json.loads((c.OUT/'recovery_actions.json').read_text());hits=read(c.OUT/'tracking/validation_development_half/CLEAR_matches.csv');hitlookup={(r['variant'],r['sequence'],int(r['frame']),int(r['track_id'])):r for r in hits};audit=[]
 for a in actions:
  r=hitlookup.get((f"{a['arm']}_s{a['seed']}",a['sequence'],a['frame'],a['track_id']));audit.append(dict(**a,native_GT=int(r['gt_id']) if r else None,native_matched=r is not None,native_IDSW=bool(r and r['IDSW']=='True')))
 c.write(c.OUT/'recovery_action_audit.csv',audit)
 if not audit:(c.OUT/'recovery_action_audit.csv').write_text('seed,sequence,arm,frame,original_frame,track_id,det_index,native_GT,native_matched,native_IDSW\n')
 actioncounts=[]
 for seed in p['seeds']:
  for arm in ARMS[1:]:
   rr=[r for r in audit if r['seed']==seed and r['arm']==arm];actioncounts.append(dict(seed=seed,arm=arm,actions=len(rr),native_matched=sum(r['native_matched'] for r in rr),native_switch_at_recovery=sum(r['native_IDSW'] for r in rr),not_native_matched=sum(not r['native_matched'] for r in rr)))
 summary=dict(label_stats=stats,training_only_enrichment=enrichment,validation_examples_and_labels_unchanged=True,training=train,means=means,paired_seed_deltas=deltas,goals=goals,action_counts=actioncounts,no_V67_training_or_tuning=True,scope='GT-free policy inference; labels from04/05/11phase-contained counterfactuals.09/13reuseddevelopment. Fixed.80/.20thresholds. Same selected checkpoint for safe-only ablation. Single-action labels do not guarantee closed-loop safety.',classification_probabilities_not_calibrated=True);c.save(c.OUT/'summary.json',summary);c.write(c.OUT/'means.csv',means);c.write(c.OUT/'paired_seed_deltas.csv',deltas);c.write(c.OUT/'label_stats.csv',stats)
 fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained');colors=['#647e95','#dfa969','#16897d']
 for ax,k in zip(axes.flat,KEYS):
  v=[r[k] for r in means];ax.bar(['V71','Safe only','Anti-handoff'],v,color=colors);ax.set_title(k+(' ↑' if k in ['IDF1','HOTA'] else ' ↓'));ax.set_ylim(0,max(max(v),1)*1.2)
  for i,x in enumerate(v):ax.text(i,x+max(max(v),1)*.02,f'{x:.3f}' if k in ['IDF1','HOTA'] else f'{x:,.1f}',ha='center',fontsize=9)
 fig.suptitle('V74 · GT-free learned late recovery on frozen V71\nMOT17-09/13 reused development windows · Three paired seeds · No V67 tuning',fontsize=13);fig.savefig(c.OUT/'comparison.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
 for seed,ax in zip(p['seeds'],axes):
  rr=read(c.OUT/'models'/f's{seed}'/'epochs.csv');ax.plot([int(r['epoch']) for r in rr],[float(r['objective']) for r in rr],color='#17897e');valid=[r for r in rr if r['eligible']=='True'];ax.scatter([int(r['epoch']) for r in valid],[float(r['objective']) for r in valid],s=14,color='#db9f53');s=next(r for r in train if r['seed']==seed);ax.scatter(s['selected_epoch'],s['best']['objective'],s=95,marker='*',color='#bd667d');ax.set_title(f'Seed {seed} · selected epoch{s["selected_epoch"]}');ax.set_xlabel('Epoch');ax.set_ylabel('Validation balanced BCE ↓')
 fig.suptitle('Gold dots: ≥1 known safe acceptance,0 unsafe/identity-risk acceptances\nNo eligible trained checkpoint → explicit reject-all epoch0 fallback',fontsize=12);fig.savefig(c.OUT/'training.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
 for ax,s in zip(axes,stats):
  v=[s['safe'],s['unsafe'],s['safe_unknown']];ax.bar(['Safe','Unsafe / no benefit','Unknown (masked)'],v,color=['#16897d','#bd697b','#8a9dab']);ax.set_ylim(0,max(max(v),1)*1.2);ax.set_title(s['phase']+' · counterfactual-labelled proposals');ax.set_ylabel('Selected examples')
  for i,x in enumerate(v):ax.text(i,x+max(max(v),1)*.02,str(x),ha='center')
 fig.suptitle('One training-only GT-guided enrichment pass; validation dataset and thresholds unchanged',fontsize=12);fig.savefig(c.OUT/'data.png',dpi=160);plt.close(fig)
 selected=sum(r['selected_epoch']>0 for r in train);verdict='Anti-handoff model သည် V71 နှိုင်းရာ requested FN/IDSW goal ကို ဖြတ်သည်။ Full-quality flags နှင့် all-seed table ကို အတူဖတ်ပါ။ Independent generalization ကို မသက်သေပြသေးပါ။' if goals['anti_handoff']['mean_FN_lower_each_seed_IDSW_not_higher'] else 'Anti-handoff model သည် meanFN လျော့ပြီး seed တစ်ခုစီ IDSW မတိုးဆိုသော requested goal ကို မပြည့်မီပါ။ GT-free inference ကို အကောင်အထည်ဖော်ပြီးဖြစ်သော်လည်း improvement/safety ကို အာမမခံပါ။'
 trainingrows=[dict(seed=r['seed'],parameters=r['parameters'],epoch=r['selected_epoch'],fallback=r['reject_all_fallback'],updates=r['updates'],train_rows=r['train_examples'],val_rows=r['validation_examples'],safe=r['best']['accepted_safe'],unsafe=r['best']['accepted_unsafe'],risk=r['best']['accepted_identity_risk']) for r in train]
 h='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V74 — GT-free learned safe recovery</title><style>body{font-family:"Myanmar Sangam MN","Noto Sans Myanmar",Arial,sans-serif;line-height:1.95;background:#edf3f5;color:#263f4d;margin:0}main{max-width:1200px;margin:auto;background:white;padding:32px}h2{margin-top:36px}.box{padding:20px;background:#e7f2ee;border-left:5px solid #18897d}.warn{background:#fff2df;border-color:#bd8d49}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:10px;border-bottom:1px solid #dce5ea;text-align:left}th{background:#edf3f7}img{width:100%;margin:18px 0}pre{white-space:pre-wrap;background:#f0f5f7;padding:18px}a{color:#087e84}</style><main><p>2026-12-14 · V74 · Training-scene counterfactual supervision + learned GT-free inference</p><h1>Safe recovery နှင့် ID-handoff risk ကို သင်ယူသော neural module</h1><div class="box"><p>'''+verdict+'''</p><p>V71 detector/OSNet/Kalman/normal association ကို မပြောင်းပါ။ GT-free late-recovery module အသစ်ကို backpropagation ဖြင့် train လုပ်သည်။ Training labels တွင်သာ GT/native identity history နှင့် split-contained counterfactual outcomes ကို သုံးသည်။ Inference မှာ GT မသုံးပါ။ V67 images/GT/features/results ကို မဖတ်ထားပါ။</p></div>
<h2>၁။ Architecture</h2><pre>Frozen E4 YOLO + OSNet → frozen V71 normal stages
                             ↓
Unused low-score boxes + unmatched retained/tentative tracks
                             ↓
GT-free proposal checks +30past/current-only features
                             ↓
Own MLP:30 →32ReLU →16ReLU →2logits (1554parameters)
           ├─ Safe-recovery confidence
           └─ Identity-risk confidence (wrong-person / ID-handoff risk)
                             ↓
Safe score ≥0.80 AND risk score ≤0.20
                             ↓
At most1 pair/frame → real Kalman/history update → tracking continues</pre><p>Sigmoid values သည် calibrated probabilities မဟုတ်ပါ။ လုပ်ငန်းတစ်ခုလုံး end-to-end backpropagation မဟုတ်ဘဲ recovery MLP သာ train လုပ်ထားသည်။ Zero-output initialization တွင် safe score≈0.018၊risk score0.5 ဖြစ်၍ epoch0 က reject-all ဖြစ်သည်။</p>
<h2>၂။ GT-free features ဘာတွေပါသလဲ?</h2><ul><li>V71 pair features18:appearance cosine၊predicted IoU၊normalized box displacement/size၊confidence၊gap၊gallery age၊ambiguity margins၊Kalman uncertainty။</li><li>ထပ်တိုး12 features:tentative/confirmed၊history length၊last-box IoU၊existing-output overlap၊matched tracks ၏ appearance/current-vector similarity၊source-vs-matched appearance margin၊other-gallery similarity/recency၊matched-box overlap၊V71 reward၊original-low eligibility။</li></ul><p>“ဒီ box က source နဲ့တူသလား?” သာမက “တခြား လက်ရှိ matched track က ပိုတူနေသလား?” ကိုပါ မြင်စေသည်။ GT ID၊previous native target ID၊raw track ID၊future frames မပါပါ။ Raw track IDs ပြောင်းသော်လည်း features မပြောင်းကြောင်း စစ်ထားသည်။</p>
<h2>၃။ Safe/unsafe examples ဘယ်လိုစုသလဲ?</h2><p>ပထမ V73 pass တွင် GT-free proposals မှ fixed sampling ဖြင့် train360/validation180 ကို ရွေးပြီး counterfactual labels တွက်ရာ training safe positives4 ခုသာ ရခဲ့သည်။ Trained model တစ်ခုမှ validation safety/acceptance စည်းကမ်း မဖြတ်၍ reject-all fallback ဖြစ်ခဲ့သည်။ ထို experiment ကို မပြောင်းဘဲ ထိန်းထားသည်။ ဒီ V74 pass သည် training-only data enrichment တစ်ကြိမ်သာ ဖြစ်သည်။ Training prefixes တွင် clean same-person source/target၊current native FN၊compatible/no previous native ID ရှိသော GT-free proposals ကို offline GT ဖြင့် ဦးစားပေးစုသည်။ Original examples ကို ဖယ်မပစ်ဘဲ ထပ်ပေါင်းထားသည်။ New full-phase outcomes မကြည့်မီ deterministic hash နှင့် one-per-GT/source-kind/10frame-block cap ထားသည်။ Validation180 examples/labels/features၊model architecture၊60epochs၊0.80/0.20 thresholds နှင့် checkpoint စည်းကမ်း အားလုံး မပြောင်းပါ။ Training-only GT-guided enrichment ဖြစ်ပြီး validation အသစ် မဟုတ်ပါ။</p><pre>GT-free proposals:
  unused low-score boxes0.10–0.60
  unmatched retained confirmed gap≤15, or previous-frame tentative
  predicted IoU≥0.20 (tentative≥0.30)
  EMA cosine≥0.60, last-high cosine≥0.55
  size ratios0.5–2.0, existing-output overlap<0.70

Train prefix ends:04f525 /05f418 /11f450.
Training recovery outcomes STOP at those boundaries.
Validation outcomes are evaluated on the suffix only.
Tracker may carry legitimate past state into validation; identities may overlap.</pre><p>Candidate တစ်ခုကို recovery တစ်ကြိမ်ထည့်ပြီး ထို split အဆုံးအထိ frozenV71 ဆက် run သည်။ Training labels ထဲကို validation suffix outcomes မဝင်ပါ။ Snapshot/no-op controls က original baseline နှင့် exact တူသည်။ Event-log pruning သည် speed optimization သာဖြစ်ပြီး output parity စစ်ထားသည်။</p>'''+table(stats,[('phase','Split'),('total','Selected proposals'),('safe','Safe label1'),('unsafe','Unsafe/no-benefit label0'),('safe_unknown','Safe label unknown'),('identity_risk','Known identity-risk1'),('risk_unknown','Identity-risk unknown')])+'''<img src="data.png" alt="Training and validation label coverage">
<h2>၄။ Labels နှင့် loss</h2><pre>Safe positive:
  known same-person source/target + compatible/no previous native ID
  target was FN and requested ID recovers it
  whole-PHASE FN lower; no GT has more IDSW
  IDF1 not lower; FP/Frag not higher

Unsafe / no benefit:
  known wrong-person/ID-handoff risk, or measured harmful outcome,
  or known identity case that fails the safe goal.
Unknown identities are not invented as GT negatives; unproven labels masked.

Identity-risk target:
  1 = known wrong-person OR previous native target ID differs from source
  0 = known same-person + compatible/no previous native target ID
 −1 = unknown / masked

L = class-balanced BCE_safe +0.5 class-balanced BCE_identity-risk</pre><p>Extra mining သည် training labels ကိုသာ ကြည့်ပြီး validation သို့မဟုတ်09/13 performance ပေါ်မှ threshold/architecture မပြောင်းပါ။ Validation ကို နှစ်ကြိမ်သုံးထားသော iterative development ဖြစ်သဖြင့် independent claim မပေးပါ။</p><p>Training labels အတွက် HOTA ကို မတွက်ထားပါ။ Final model comparison မှာ HOTA ပါသည်။ GT/native ID သည် label generation အတွက်သာဖြစ်ပြီး runtime feature မဟုတ်ပါ။ Balanced BCE ဖြင့် rare safe examples ကို သင်ယူစေသော်လည်း outputs ကို physical probability ဟု မဖတ်ပါနှင့်။</p>
<h2>၅။ Training နှင့် checkpoint selection</h2><p>60epochs၊AdamW lr0.001၊batch64၊seed သုံးခု။ Normalizer ကို labelled training examples ပေါ်မှာသာ fit လုပ်သည်။ Validation objective သည် balancedBCE_safe+0.5balancedBCE_risk ဖြစ်သည်။ Fixed0.80/0.20 policy က knownsafe အနည်းဆုံး1 ခု လက်ခံပြီး knownunsafe0၊knownrisk0 ဖြစ်သော epochs ထဲမှ minimum objective ကို ရွေးသည်။ မရှိလျှင် explicit reject-all epoch0 ကို ယူသည်။ Unknown validation labels အတွက် safety proof မရပါ။</p>'''+table(trainingrows,[('seed','Seed'),('parameters','Parameters'),('updates','Updates'),('epoch','Selected epoch'),('fallback','Reject-all fallback'),('train_rows','Train labelled rows'),('val_rows','Validation labelled rows'),('safe','Val safe accepted'),('unsafe','Val unsafe accepted'),('risk','Val risk accepted')])+'''<img src="training.png" alt="Validation selection curves"><p>09/13 tracking metrics သို့မဟုတ် V67 ကို checkpoint/threshold ရွေးရန် မသုံးပါ။ Safe-only ablation သည် checkpoint တူတူကို သုံးပြီး risk threshold ကိုသာ ဖယ်ထားသည်။ Training ablation သီးခြား မဟုတ်ပါ။</p>
<h2>၆။ V71 နှင့် automatic tracking comparison</h2>'''+table(means,[('arm','Policy')]+[(k,k) for k in KEYS])+'''<img src="comparison.png" alt="GT-free tracking comparisons"><p>GT-selected individual fixes မဟုတ်ပါ။ Model ကို repeated late recovery လုပ်ခွင့်ပေးပြီး sequence တစ်ခုလုံး automatic run လုပ်ထားသည်။ All3seeds reported; model per-seed ကိုသာ runပြီး native combined metrics ကို mean ယူထားသည်။ IDF1/HOTA ကို frame-chunk ပျမ်းမျှ မယူပါ။</p>
<h2>၇။ Seed တစ်ခုချင်း differences</h2>'''+table(deltas,[('arm','Policy'),('seed','Seed')]+[(k,'Δ '+k) for k in KEYS])+'''<pre>'''+html.escape(json.dumps(goals,indent=2))+'''</pre>
<h2>၈။ Recovery updates မှာ native ID switches ရှိသလား?</h2>'''+table(actioncounts,[('seed','Seed'),('arm','Policy'),('actions','Recovery actions'),('native_matched','Native matched'),('native_switch_at_recovery','Native IDSW at recovery'),('not_native_matched','Not native matched')])+'''<p>Native switch တစ်ခုဖြစ်ခြင်းသည် strict wrong-person association ဟု မဆိုလိုပါ။ Same-person IDဟောင်း/အသစ် handoff လည်း ဖြစ်နိုင်သည်။ Not-native-matched သည် FP သို့မဟုတ် ignored ဖြစ်နိုင်သဖြင့် အားလုံးကို FP ဟု မခေါ်ပါ။ Whole-sequence IDSW/IDF1/HOTA နှင့် အတူဖတ်ရပါမည်။</p>
<h2>၉။ ကန့်သတ်ချက်နှင့် အဓိပ္ပာယ်</h2><div class="box warn"><p>ဤရလဒ်သည် ယခင်သုံးဖူးသော MOT17-09/13 development windows ပေါ်ကဖြစ်ပြီး independent test မဟုတ်ပါ။ Single-action counterfactual labels မှ သင်ယူထားသော်လည်း deployment တွင် repeated actions ကြောင့် state distribution ပြောင်းနိုင်သည်။ Validation known errors0 သည် deployment ID handoff0 အာမခံချက် မဟုတ်ပါ။ Training/validation identities temporal boundary ကို ဖြတ်နိုင်သည်။ Confidence intervals မတွက်ထားပါ။</p></div><p>ပိုကောင်းသလားကို actual comparison နှင့် per-seed goal flags ပေါ်မှသာ ပြောရပါမည်။ New neural module train ဖြစ်ခြင်း၊GT-free inference ဖြစ်ခြင်းနှင့် tracking performance တိုးခြင်းတို့ကို သီးခြားစစ်ထားသည်။</p>
<h2>၁၀။ Artifacts</h2><ul><li><a href="../../learned_safe_recovery_v73/results/report_my.html">Archived first-pass V73 report (safe-positive scarcity)</a> · <a href="extra_collection_stats.json">Training-only enrichment counts</a></li><li><a href="summary.json">Full summary</a> · <a href="means.csv">Metrics</a> · <a href="paired_seed_deltas.csv">All seed deltas</a></li><li><a href="plan.json">Frozen precollection plan</a> · <a href="examples_metadata.json">All selected proposals metadata</a> · <a href="label_stats.csv">Safe/unsafe/unknown counts</a></li><li><a href="feature_names.json">Exact30 feature names</a> · <a href="recovery_action_audit.csv">Accepted actions/native identity audit</a></li><li><a href="collection_checks.json">GT-free collection parity</a> · <a href="GT_split_checks.json">Temporal split boundaries</a> · <a href="model_tests.json">Model gate tests</a> · <a href="feature_tests.json">Raw-ID invariance test</a></li><li><a href="tracking/validation_development_half/independent_identity.csv">Independent global IDTP checks</a> · <a href="replay_checks.json">V71 archive parity</a></li></ul></main></html>''';(c.OUT/'report_my.html').write_text(h);print(json.dumps(summary,indent=2));print('REPORT COMPLETE',flush=True)
if __name__=='__main__':main()
