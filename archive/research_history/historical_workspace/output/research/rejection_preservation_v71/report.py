import common as c
import os,json,csv,statistics,html
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mpl-v71')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
KEYS=['IDF1','HOTA','FP','FN','IDSW','Frag'];ARMS=['V66_frozen','V69_frozen','continuation_control','preserve_rejection'];NAMES=['V66 frozen','V69 frozen','Continuation control','Rejection preservation']
def read(p):
 with p.open() as h:return list(csv.DictReader(h))
def table(rr,cols):
 def fmt(v):return f'{v:,.4f}' if isinstance(v,float) else html.escape(str(v))
 return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(label)+'</th>' for k,label in cols)+'</tr>'+''.join('<tr>'+''.join('<td>'+fmt(r[k])+'</td>' for k,label in cols)+'</tr>' for r in rr)+'</table></div>'
def main():
 p=c.verify();rows=read(c.OUT/'tracking/validation_development_half/metrics.csv');co=[r for r in rows if r['sequence']=='COMBINED_SEQ'];means=[];deltas=[];goals={};train=[]
 for arm,name in zip(ARMS,NAMES):
  rr=[r for r in co if r['variant'].startswith(arm+'_s')];assert len(rr)==3;means.append(dict(arm=arm,name=name,**{k:statistics.mean(float(r[k]) for r in rr) for k in KEYS}))
 for arm in p['arms']:
  for seed in p['seeds']:train.append(json.loads((c.OUT/'models'/arm/f's{seed}'/'summary.json').read_text()))
 for arm in p['arms']:
  for ref in ['V66_frozen','V69_frozen']:
   dd=[]
   for seed in p['seeds']:
    a=next(r for r in co if r['variant']==f'{arm}_s{seed}');b=next(r for r in co if r['variant']==f'{ref}_s{seed}');r=dict(arm=arm,reference=ref,seed=seed,**{k:float(a[k])-float(b[k]) for k in KEYS});dd.append(r);deltas.append(r)
   core=statistics.mean(r['FN'] for r in dd)<0 and all(r['FN']<=0 and r['IDSW']<=0 for r in dd);quality=core and all(r['IDF1']>=-1e-9 and r['HOTA']>=-1e-9 for r in dd);goals[arm+'_vs_'+ref]=dict(core_FN_IDSW_goal=core,full_quality_goal=quality,mean_delta={k:statistics.mean(r[k] for r in dd) for k in KEYS})
 stats=json.loads((c.OUT/'collection_stats.json').read_text());seedtargets=json.loads((c.OUT/'seed_target_counts.json').read_text());refs=json.loads((c.OUT/'reference_validation.json').read_text());validation=refs+[dict(seed=r['seed'],arm=r['arm'],**r['best']) for r in train];summary=dict(means=means,paired_seed_deltas=deltas,goals=goals,training=train,validation_rejection=validation,collection=stats,seed_specific_target_counts=seedtargets,scope='04/05/11 temporal train/selection;09/13 reused development windows. No V67 scene collection/training/tuning/evaluation. No independent generalization claim.',selected_nonzero_models=sum(r['best_epoch']>0 for r in train if r['arm']=='preserve_rejection'));c.save(c.OUT/'summary.json',summary);c.write(c.OUT/'means.csv',means);c.write(c.OUT/'paired_seed_deltas.csv',deltas);c.write(c.OUT/'validation_rejection.csv',validation)
 fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained');colors=['#476078','#8196b2','#dda86b','#17897d'];short=['V66','V69','Control','Preserve']
 for ax,k in zip(axes.flat,KEYS):
  v=[r[k] for r in means];ax.bar(short,v,color=colors);ax.set_title(k+(' ↑' if k in ['IDF1','HOTA'] else ' ↓'));ax.set_ylim(0,max(max(v),1)*1.2)
  for i,x in enumerate(v):ax.text(i,x+max(max(v),1)*.02,f'{x:.3f}' if k in ['IDF1','HOTA'] else f'{x:,.1f}',ha='center',fontsize=9)
 fig.suptitle('V71 · V66 rejection-preserving training\nMOT17-09/13 reused development windows · Three paired seeds · No V67 data',fontsize=14);fig.savefig(c.OUT/'comparison.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
 for seed,ax in zip(p['seeds'],axes):
  for arm,color in [('continuation_control','#d99c50'),('preserve_rejection','#17897d')]:
   rr=read(c.OUT/'models'/arm/f's{seed}'/'epochs.csv');ax.plot([int(r['epoch']) for r in rr],[float(r['selection_objective']) for r in rr],color=color,label=arm);valid=[r for r in rr if r['eligible']=='True'];ax.scatter([int(r['epoch']) for r in valid],[float(r['selection_objective']) for r in valid],color=color,s=13);s=next(r for r in train if r['seed']==seed and r['arm']==arm);ax.scatter(s['best_epoch'],s['best']['selection_objective'],color=color,s=90,marker='*')
  ax.set_title(f'Seed{seed}');ax.set_xlabel('Additional epoch');ax.set_ylabel('Validation matching objective ↓');ax.legend(fontsize=8)
 fig.suptitle('Dots = rejection-eligible checkpoints · Star = selected checkpoint · Epoch0 may be selected',fontsize=13);fig.savefig(c.OUT/'training.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
 for seed,ax in zip(p['seeds'],axes):
  rr=[next(r for r in validation if r['seed']==seed and r['arm']==arm) for arm in ARMS];v=[100*r['flip_rate'] for r in rr];ax.bar(short,v,color=colors);ax.axhline(1,color='#b45f76',ls='--',label='1% validation eligibility limit');ax.set_title(f'Seed{seed}');ax.set_ylabel('Protected-edge flip rate (%)');ax.set_ylim(0,max(max(v),1)*1.3);ax.legend(fontsize=7)
  for i,x in enumerate(v):ax.text(i,x+.05,f'{x:.3f}%',ha='center',fontsize=8)
 fig.suptitle('Same fixed04/05/11 validation contexts · V66 rejection edges excluding known positives\nThis is teacher consistency, not GT accuracy; unknown labels are not hard negatives',fontsize=12);fig.savefig(c.OUT/'rejection.png',dpi=160);plt.close(fig)
 data=[dict(phase=phase,groups=stats[phase+'_groups'],protected=stats[phase+'_protected'],known=stats[phase+'_known_negative'],unknown=stats[phase+'_unknown'],exempt=stats[phase+'_exempt_positive']) for phase in ['train','selection']];trainingrows=[dict(seed=r['seed'],arm=r['arm'],epoch=r['best_epoch'],updates=r['updates'],selected_changed=r['selected_weights_changed'],executed_changed=r['executed_weights_changed'],initial=r['initial']['selection_objective'],selected=r['best']['selection_objective'],known_flips=r['best']['known_flips'],flip_pct=100*r['best']['flip_rate']) for r in train]
 verdict='Candidate သည် V66 နှင့် V69 နှစ်ခုလုံးပေါ် full-quality goal ကို ဖြတ်သည်။ သို့သော် development comparison ဖြစ်၍ independent generalization မသက်သေပြသေးပါ။' if all(goals['preserve_rejection_vs_'+ref]['full_quality_goal'] for ref in ['V66_frozen','V69_frozen']) else 'Candidate သည် V66 နှင့် V69 နှစ်ခုလုံးကို ကျော်သော predeclared full-quality goal ကို မပြည့်မီပါ။ Rejection ထိန်းနိုင်ခြင်းနှင့် tracking ပိုကောင်းခြင်းကို သီးခြားဖတ်ရပါမည်။'
 h='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V71 — Rejection preservation training</title><style>body{font-family:"Myanmar Sangam MN","Noto Sans Myanmar",Arial,sans-serif;line-height:1.95;background:#edf3f5;color:#263f4d;margin:0}main{max-width:1200px;margin:auto;background:white;padding:32px}h2{margin-top:36px}.box{padding:20px;background:#e7f3ef;border-left:5px solid #18897e}.warn{background:#fff2df;border-color:#bd8b47}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:10px;border-bottom:1px solid #dce5ea;text-align:left}th{background:#edf3f7}img{width:100%;margin:18px 0}pre{white-space:pre-wrap;padding:18px;background:#f0f5f7}a{color:#087f84}</style><main><p>2026-12-14 · V71 · Frozen-plan training experiment</p><h1>V66 ရဲ့ no-match rejection ကို ထိန်း၍ matching ဆက်လေ့ကျင့်ခြင်း</h1><div class="box"><p>'''+verdict+'''</p><p>V67 sequences ကို collection၊training၊checkpoint selection၊tracking comparison အတွက် မသုံးထားပါ။ Detector၊OSNet၊V31 anchor၊scalers၊Kalman၊IoU gate နှင့် lifecycle မပြောင်းပါ။ Neural residual parameters596 ခုကိုသာ backpropagation ဖြင့် လေ့ကျင့်ထားသည်။</p></div>
<h2>၁။ ဘာကြောင့် ဒီစမ်းသပ်မှု လုပ်သလဲ?</h2><p>V69 audit တွင် V66 က reject လုပ်ထားသော queries အများအပြားကို V69 က accept လုပ်လာပြီး switches အပိုဖြစ်သည်။ Candidate ranking ကောင်းလာရုံဖြင့် accept/no-match calibration ကို မအာမခံပါ။ ဒီ experiment သည် “matching သင်ယူသော်လည်း ယခင်ယုံကြည်စိတ်ချရသော rejection ကို အလွယ်မဖျက်ရန်” စမ်းခြင်း ဖြစ်သည်။</p>
<h2>၂။ Teacher rejection ဘယ်လိုသတ်မှတ်သလဲ?</h2><pre>On the same training-scene stage state:
  Calculate frozen V66 rewards for every allowed edge.
  If the row's maximum allowed reward ≤0:
      V66 independently rejects ALL candidates in that row.

  Known GT positive edge → EXEMPT (allowed to improve).
  Known GT negative edge → preserve with weight1.
  Unknown identity edge → soft teacher distillation with weight0.25.

Unknown is NOT relabeled as a GT negative.</pre><p>Teacher V66 သည် GT မဟုတ်ပါ။ Unknown correct matches ကိုပါ teacher က reject လုပ်ထားနိုင်သဖြင့် unknown distillation သည် recall ကို ထိခိုက်နိုင်သည်။ GT က positive ဟု ရှင်းလင်းသော edges ကိုတော့ preserve မလုပ်ဘဲ supervised matching မှ သင်ယူခွင့် ပေးထားသည်။</p>'''+table(data,[('phase','Split'),('groups','New rejection groups'),('protected','Protected edges'),('known','GT-known negatives'),('unknown','Unknown/distilled edges'),('exempt','GT-positive exemptions')])+'''<p>အပေါ် counts သည် mining-stage pooled counts ဖြစ်သည်။ Training မစမီ seed-specific teacher ကို အသုံးပြု၍ အောက်ပါအတိုင်း targets ပြန်တွက်ထားသည်။</p>'''+table(seedtargets,[('seed','Teacher/student seed'),('phase','Split'),('groups','Groups'),('protected','Protected edges'),('known_negative','GT-known negatives'),('unknown','Unknown'),('exempt_positive','GT-positive exemptions')])+'''<p>Preflight မှာ pooled contexts ၏ teacher targets ကို seed မတူဘဲ ရောသုံးမိခြင်းကို epoch0 check က ဖမ်းမိခဲ့သည်။ Optimizer update မစမီ ပြင်ထားပြီး seed တစ်ခုစီ၏ V66 ဖြင့် rewards/protected masks ပြန်တွက်ထားသည်။ မူလ plan/data/code ကို ထိန်းထားပြီး protocol amendment ဖြင့် corrected entrypoints ကို မှတ်တမ်းတင်ထားသည်။ Training settings နှင့် selection constraint မပြောင်းပါ။</p><p>04/05/11 မှ frozen V66/V69 trajectories၊seed သုံးခုဖြင့် စုထားသည်။ Train cutoff04=525၊05=418၊11=450 ဖြစ်ပြီး နောက်ပိုင်းသည် validation ဖြစ်သည်။ Groups/edges သည် repeated contexts ဖြစ်ပြီး unique people မဟုတ်ပါ။ Legacy22,910 training queries နှင့် V69 train groups1,197 / validation groups1,298 ကိုလည်း သုံးထားသည်။ Temporal split ဖြစ်၍ identities မတူသော independent split မဟုတ်ပါ။</p>
<h2>၃။ Loss အသစ်က ဘာလုပ်သလဲ?</h2><pre>r_T = frozen V66 reward
r_S = student reward
target = min(r_T, −0.05)

L_reject = weighted mean[ ReLU(r_S − target)² ]
weight = 1 for known negative; 0.25 for unknown; 0 for known positive.

Student rejection stronger than teacher → no penalty.
Student rejection weaker / becomes acceptance → penalty.

Common matching loss:
  L_legacy-row + 0.5 L_oldgroup-row + 0.25 L_rival-column
  + 0.25 L_rejectgroup-known-row + 0.01 L_anchor

Continuation control = common matching loss
Preserve candidate = common matching loss + 0.5 L_reject</pre><p>V69 ၏ symmetric ambiguity shrinkage ကို new arms နှစ်ခုလုံးတွင် ဖယ်ထားသည်။ ဒါကြောင့် preserve နှင့် continuation control ကြား ကွာခြားချက်က rejection term တစ်ခုတည်း ဖြစ်သည်။ V69 နှင့်ယှဉ်ရာမှာတော့ data/loss/selection ပုံစံ အများအပြားကွာသဖြင့် pure single-term ablation ဟု မဆိုပါ။</p>
<h2>၄။ Validation ဖြင့် checkpoint ရွေးခြင်း</h2><pre>Additional16epochs · AdamW lr0.0001 · batch128 · 2864 updates/arm/seed
Both arms start from the SAME V66 seed checkpoint.
Same data stream / batches / steps; all3seeds reported.

Eligible checkpoint:
  known-negative protected-edge flips =0
  all protected-edge flip rate ≤1%
  flip = studentreward >1e−5 (numerical tolerance)
  raw reward>0 flips are also reported.

Among eligible epochs, minimize ONLY04/05/11 validation objective:
0.4 legacy CE +0.2 oldgroup-row CE +0.2 rival-column CE
                                   +0.2 rejectgroup-known-row CE

Epoch0 (original V66) stays eligible.
09/13 tracking metrics and V67 are NOT used for selection.</pre>'''+table(trainingrows,[('seed','Seed'),('arm','Arm'),('epoch','Selected epoch'),('updates','Updates'),('selected_changed','Selected weights changed'),('executed_changed','Executed weights changed'),('known_flips','Selected known-negative flips'),('flip_pct','Selected protected flip %')])+'''<p>Epoch0 ရွေးလျှင် training မလုပ်ခဲ့ခြင်း မဟုတ်ပါ။ Training ကို run ခဲ့သော်လည်း validation constraint/objective အရ V66 ကိုပဲ ပြန်ရွေးခြင်း ဖြစ်သည်။ Constraint သည် offline edge consistency ဖြစ်၍ runtime zero extra switches အာမမခံပါ။ Unknown distillation ကိုလည်း correctness ဟု မတွက်ပါ။</p><img src="training.png" alt="Validation checkpoint selection">
<h2>၅။ V66/V69 နဲ့ rejection ကို တိုက်ရိုက်နှိုင်းခြင်း</h2>'''+table(validation,[('seed','Seed'),('arm','Model'),('known_negative','Known-negative edges'),('known_flips','Known-negative flips'),('protected','All protected edges'),('flips','Tolerance-aware flips'),('raw_flips','Raw >0 flips'),('flip_rate','Flip rate'),('eligible','Eligible')])+'''<img src="rejection.png" alt="Protected rejection flip rates">
<h2>၆။ Tracking ရလဒ်</h2>'''+table(means,[('name','Model')]+[(k,k) for k in KEYS])+'''<img src="comparison.png" alt="V66 V69 and new training comparison"><p>Seed သုံးခု၏ native combined-sequence metrics ပျမ်းမျှ ဖြစ်သည်။ Same cached E4 detections နှင့် originalIoU/K4 ကို သုံးသည်။ Counts သည် person-frame/events ဖြစ်ပြီး unique people မဟုတ်ပါ။ IDF1/HOTA ကို chunk-average မလုပ်ထားပါ။ V66/V69 references ကို archived outputs နှင့် byte-exact ပြန်ထုတ်ထားသည်။</p>
<h2>၇။ Seed တစ်ခုချင်း paired differences</h2>'''+table(deltas,[('arm','New arm'),('reference','Reference'),('seed','Seed')]+[(k,'Δ '+k) for k in KEYS])+'''<p>Counts အတွက် negative၊IDF1/HOTA အတွက် positive က ကောင်းခြင်း ဖြစ်သည်။ Best seed ကိုသာ ပြမထားပါ။</p><pre>'''+html.escape(json.dumps(goals,indent=2))+'''</pre>
<h2>၈။ Scene တစ်ခုချင်း</h2>'''+table([r for r in rows if r['sequence']!='COMBINED_SEQ'],[('sequence','Scene'),('variant','Model/seed')]+[(k,k) for k in KEYS])+'''
<div class="box warn"><p>ဤ comparison သည် ယခင်သုံးဖူးပြီးသော MOT17-09/13 development windows ပေါ်မှ ဖြစ်သည်။ Independent external result အသစ် မဟုတ်ပါ။ V67 failure analysis မှ motivation ရခဲ့သော်လည်း ထို scenes ၏ images/GT/features/results ကို ဤ experiment အတွက် မဖတ်ထားပါ။ Validation rejection ထိန်းနိုင်ခြင်းသည် wrong-person association အားလုံး ပြေလည်ခြင်း မဟုတ်ပါ။ Teacher data ကို နောက် new-policy states အားလုံးတွင် မဖုံးနိုင်သေးပါ။ Confidence intervals မတွက်ထားပါ။</p></div>
<h2>၉။ Files နှင့် verification</h2><ul><li><a href="summary.json">Full summary</a> · <a href="means.csv">Mean metrics</a> · <a href="paired_seed_deltas.csv">All seed deltas</a> · <a href="validation_rejection.csv">Rejection measurements</a></li><li><a href="plan.json">Precollection frozen plan</a> · <a href="freeze_lock.json">Freeze lock</a> · <a href="protocol_amendment.json">Pre-update seed-target correction</a> · <a href="seed_target_counts.json">Actual seed-specific target counts</a> · <a href="collection_stats.json">New rejection data counts</a></li><li><a href="train_metadata.json">Training metadata</a> · <a href="selection_metadata.json">Validation metadata</a> · <a href="collection_checks.json">Observer parity</a> · <a href="loss_tests.json">Asymmetric-loss tests</a></li><li><a href="replay_checks.json">Reference/runtime checks</a> · <a href="tracking/validation_development_half/independent_identity.csv">Independent global IDTP checks</a></li></ul></main></html>''';(c.OUT/'report_my.html').write_text(h);print(json.dumps(summary,indent=2));print('REPORT COMPLETE',flush=True)
if __name__=='__main__':main()
