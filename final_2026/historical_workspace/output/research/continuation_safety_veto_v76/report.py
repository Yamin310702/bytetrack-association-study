import boot as b
import json,pickle,collections,statistics,html,os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mpl-v76')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ARMS=['V71','V74','veto'];KEYS=['FN','FP','IDSW','Frag','IDF1','HOTA']
def table(rr,keys):
 def fmt(v):return f'{v:,.4f}' if isinstance(v,float) else html.escape(str(v))
 return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+fmt(r.get(k,''))+'</td>' for k in keys)+'</tr>' for r in rr)+'</table></div>'
def main():
 p=b.verify();rr=b.read(b.OUT/'tracking/validation_development_half/metrics.csv');combined=[r for r in rr if r['sequence']=='COMBINED_SEQ'];means=[];delta=[];goals={};training=[json.loads((b.OUT/'models'/f's{s}'/'summary.json').read_text()) for s in p['seeds']];stats=json.loads((b.OUT/'data_stats.json').read_text());mining=json.loads((b.OUT/'selection_stats.json').read_text());labels=json.loads((b.OUT/'labels.json').read_text());actions=json.loads((b.OUT/'actions.json').read_text());hits=b.read(b.OUT/'tracking/validation_development_half/CLEAR_matches.csv')
 for arm in ARMS:
  rows=[r for r in combined if r['variant'].startswith(arm+'_s')];assert len(rows)==3;means.append(dict(arm=arm,**{k:statistics.mean(float(r[k]) for r in rows) for k in KEYS}))
 for reference in ['V71','V74']:
  dd=[]
  for seed in p['seeds']:
   a=next(r for r in combined if r['variant']==f'veto_s{seed}');old=next(r for r in combined if r['variant']==f'{reference}_s{seed}');r=dict(reference=reference,seed=seed,**{k:float(a[k])-float(old[k]) for k in KEYS});dd.append(r);delta.append(r)
  goals[reference]=dict(mean_FN_lower=statistics.mean(r['FN'] for r in dd)<0,each_seed_IDSW_not_higher=all(r['IDSW']<=0 for r in dd),each_seed_FN_not_higher=all(r['FN']<=0 for r in dd),full_quality_all_seeds=all(r['FN']<=0 and r['FP']<=0 and r['IDSW']<=0 and r['Frag']<=0 and r['IDF1']>=-1e-9 and r['HOTA']>=-1e-9 for r in dd))
 actioncounts=[]
 for seed in p['seeds']:
  for arm in ['V74','veto']:
   aa=[r for r in actions if r['seed']==seed and r['arm']==arm];actioncounts.append(dict(seed=seed,arm=arm,accepted_actions=len(aa),native_switch_at_action=sum(any(h['variant']==f'{arm}_s{seed}' and h['sequence']==a['sequence'] and int(h['frame'])==a['frame'] and int(h['track_id'])==a['track_id'] and h['IDSW']=='True' for h in hits) for a in aa)))
 # Identity event differences are diagnostic only; never alter selected models/settings.
 extras=[];avoided=[]
 for seed in p['seeds']:
  for seq in p['comparison_scenes']:
   orig={(int(h['frame']),int(h['gt_id'])) for h in hits if h['variant']==f'V74_s{seed}' and h['sequence']==seq and h['IDSW']=='True'};new={(int(h['frame']),int(h['gt_id'])) for h in hits if h['variant']==f'veto_s{seed}' and h['sequence']==seq and h['IDSW']=='True'};offset=next(r['info']['first_original_frame']-1 for r in p['inputs'] if r['seed']==seed and r['sequence']==seq)
   extras.extend(dict(seed=seed,sequence=seq,frame=f,original_frame=f+offset,GT=g) for f,g in sorted(new-orig));avoided.extend(dict(seed=seed,sequence=seq,frame=f,original_frame=f+offset,GT=g) for f,g in sorted(orig-new))
 summary=dict(means=means,paired_deltas=delta,goals=goals,training=training,data_stats=stats,mining=mining,actions=actioncounts,additional_switches_vs_V74=extras,avoided_switches_vs_V74=avoided,no_V67_or_V75_frame_training=True,scope='04/05/11 training prefixes and selection suffixes only.09/13 reused development final comparison, no tuning. V74 selection/ranking frozen; own new1554parameter backprop-trained veto can refuse a chosen action. No independent test or calibrated probabilities.')
 b.save(b.OUT/'summary.json',summary);b.write(b.OUT/'means.csv',means);b.write(b.OUT/'paired_deltas.csv',delta);b.write(b.OUT/'action_counts.csv',actioncounts)
 fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
 for ax,k in zip(axes.flat,KEYS):
  vv=[r[k] for r in means];ax.bar(ARMS,vv,color=['#73889e','#c4778a','#278e82']);ax.set_title(k+(' ↑' if k in ['IDF1','HOTA'] else ' ↓'));ax.set_ylim(0,max(max(vv),1)*1.18)
  for i,v in enumerate(vv):ax.text(i,v+max(max(vv),1)*.02,f'{v:.3f}' if k in ['IDF1','HOTA'] else f'{v:,.1f}',ha='center')
 fig.suptitle('V76 · Backprop-trained continuation-safety veto\nMOT17-09/13 reused development · 3 paired seeds · No V67 tuning',fontsize=13);fig.savefig(b.OUT/'comparison.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
 for ax,s in zip(axes,training):
  hist=b.read(b.OUT/'models'/f's{s["seed"]}'/'epochs.csv');ax.plot([int(r['epoch']) for r in hist],[float(r['objective']) for r in hist],color='#248e82');eligible=[r for r in hist if r['eligible']=='True'];ax.scatter([int(r['epoch']) for r in eligible],[float(r['objective']) for r in eligible],color='#d2a75c',s=12);ax.scatter(s['selected_epoch'],s['best']['objective'],marker='*',s=110,c='#bd617b');ax.set_title(f'Seed{s["seed"]} · selected epoch{s["selected_epoch"]}');ax.set_xlabel('Epoch');ax.set_ylabel('Validation balanced BCE ↓')
 fig.suptitle('Fixed60 epochs · selection on04/05/11 only\nEligible: ≥1known safe accepted,0known unsafe/risk accepted; otherwise reject-all epoch0');fig.savefig(b.OUT/'training.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
 for ax,phase in zip(axes,['train','selection']):
  vals=[sum(r['phase']==phase and r['safe_label']==k for r in labels) for k in [1,0,-1]];ax.bar(['Safe','Defer / no full benefit','Unknown'],vals,color=['#278e82','#c4778a','#8b9dad']);ax.set_title(phase+f' · {sum(vals)} examples');ax.tick_params(axis='x',labelrotation=10);ax.set_ylim(0,max(vals)*1.17)
  for i,v in enumerate(vals):ax.text(i,v+max(vals)*.02,str(v),ha='center')
 fig.suptitle('Original597 examples retained + fixed-cap on-policy hard-example mining');fig.savefig(b.OUT/'data.png',dpi=160);plt.close(fig)
 trainingrows=[dict(seed=r['seed'],epoch=r['selected_epoch'],reject_all=r['reject_all_fallback'],updates=r['updates'],train_rows=r['train_rows'],val_rows=r['validation_rows'],val_safe=r['best']['accepted_safe'],val_unsafe=r['best']['accepted_unsafe'],val_risk=r['best']['accepted_risk'],joint_val_safe=r['best']['intersection_safe']) for r in training]
 diagnostics=json.loads((b.OUT/'training_diagnostic_summary.json').read_text()) if (b.OUT/'training_diagnostic_summary.json').exists() else [];diagrows=[]
 for d in diagnostics:
  hist=b.read(b.OUT/'models'/f's{d["seed"]}'/'epochs.csv');diagrows.append(dict(seed=d['seed'],min_BCE_epoch=d['diagnostic_min_BCE_epoch'],min_BCE=d['measure']['objective'],epoch60_BCE=float(hist[-1]['objective']),safe_accepted=d['measure']['accepted_safe'],unsafe_accepted=d['measure']['accepted_unsafe'],risk_accepted=d['measure']['accepted_risk'],joint_unsafe=d['measure']['intersection_unsafe']))
 summary['training_diagnostics']=diagnostics;b.save(b.OUT/'summary.json',summary)
 requested=goals['V71']['mean_FN_lower'] and goals['V71']['each_seed_IDSW_not_higher'];verdict='V71 နှိုင်းရာ meanFN လျော့ပြီး seedတစ်ခုချင်း IDSW မတိုးဆိုသော requested goal ကို ဤ development comparison တွင် ဖြတ်ပါသည်။ Full-quality table နှင့် independent-test limitation ကိုလည်း ဖတ်ရပါမည်။' if requested else 'V71 နှိုင်းရာ meanFN လျော့ပြီး seedတစ်ခုချင်း IDSW မတိုးဆိုသော requested goal ကို မပြည့်မီပါ။ Model ကို တကယ် backpropagation ဖြင့် train လုပ်ထားသော်လည်း အလိုအလျောက် တိုးတက်မည်ဟု အာမမခံပါ။'
 h='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V76 · Learned continuation-safety veto</title><style>body{margin:0;background:#edf3f5;color:#243e4d;font-family:"Myanmar Sangam MN","Noto Sans Myanmar",Arial,sans-serif;line-height:1.95}main{max-width:1180px;margin:auto;padding:30px;background:white}h2{margin-top:35px}.box{background:#e6f2ee;padding:20px;border-left:5px solid #278e82}.warn{background:#fff1de;border-color:#cf9850}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:10px;border-bottom:1px solid #dbe5ea;text-align:left}th{background:#eef3f7}img{width:100%;margin:18px 0}pre{white-space:pre-wrap;background:#eef4f6;padding:18px}a{color:#087d83}</style><main><p>2026-12-14 · V76 · One fixed-protocol training experiment</p><h1>လေ့ကျင့်ထားသော safety veto က recovery ကို ပိုလုံခြုံစေသလား?</h1><div class="box"><p>'''+verdict+'''</p><p>V71/V74 original models၊E4 detections၊OSNet၊Kalman နှင့် lifecycle ကို မပြောင်းပါ။ Train လုပ်သော module အသစ်သည် V74 ရွေးပြီးသော recovery ကို လက်ခံ/ငြင်းရန်ဖြစ်သည်။ Original V74 ranking ကို အစားမထိုးပါ။</p></div>
<h2>၁။ ဒီ training က ဘာကို ပြောင်းသလဲ?</h2><pre>E4 YOLO + OSNet [frozen]
        ↓
Own V71 tracker: Kalman + normal association + lifecycle [frozen]
        ↓
Original V74 recovery selector [frozen]
        ↓ selects at most1candidate
NEW safety-veto MLP:30 →32ReLU →16ReLU →2logits
        ├─ safe-to-recover score
        └─ defer-risk score: ambiguity / identity-conflict risk
        ↓
Accept only when safe≥0.80 AND risk≤0.20
Otherwise leave unmatched; do not choose a second candidate
        ↓
Real KF/history update and closed-loop tracking</pre><p>Trainable parameters1554 ရှိပြီး ReLU hidden layers၊BCE-with-logits loss၊inference sigmoid သုံးသည်။ V74 MLP1554parameters သည် frozen ဖြစ်သည်။ Detection+tracking တစ်ခုလုံး end-to-end train လုပ်ခြင်း မဟုတ်ပါ။ GT၊native ID၊future frames သည် runtime features မဟုတ်ပါ။ Sigmoid scores သည် calibrated safety probabilities မဟုတ်ပါ။</p>
<h2>၂။ Training examples ဘယ်လို ပိုကောင်းအောင် စုသလဲ?</h2><p>04/05/11 scenes ထဲမှာ frozenV74 ကို automatic run လုပ်ပြီး actual on-policy states မှ proposals စုသည်။ Original597examples ကို မဖယ်ဘဲ ထပ်ပေါင်းသည်။ Source/target crop ထဲတွင် plausible GT people တစ်ယောက်ထက်ပိုရှိသော ambiguity၊known person mismatch/previous native ID conflict နှင့် clean compatible same-person candidate ဟူ၍ offline labels ခွဲသည်။ Ambiguous crop ကို risk1 ပေးခြင်းသည် “personမှားကြောင်း အတည်ပြုသည်” ဟု မဆိုလိုပါ—မသေချာသဖြင့် defer လုပ်ရန် supervision ဖြစ်သည်။</p><p>မူလ frame နံပါတ်အလိုက် V75 switches ကို အလွတ်ကျက်မစေရန်09/13 diagnostics ကို collection/training/checkpoint selection အတွက် မဖတ်ပါ။ V67 လည်း မသုံးပါ။ GT ကို label/mining/evaluation အတွက်သာသုံးပြီး inference မှာ မသုံးပါ။</p><pre>Train prefix ends:04f525 /05f418 /11f450.
On-policy selection examples:04/05/11 suffixes only.
Per-scene caps before outcome labels:
  Train:ambiguous24 /conflict24 /clean12
  Selection:ambiguous12 /conflict12 /clean6
Include all selected V74 actions on those scenes; exact contexts deduplicated.
Original180 selection cases retained; extra validation collection predetermined.
This is iterative development, not a fresh independent validation claim.</pre><pre>'''+html.escape(json.dumps(mining,indent=2))+'''</pre><img src="data.png" alt="Label coverage">
<h2>၃။ Continuation-aware labels ဆိုတာ?</h2><p>Ambiguity/conflict ရှိကြောင်း offline GT ဖြင့် သိထားသော hard cases ကို safe0/risk1 ဖြင့် supervise လုပ်သည်။ Clean candidate များအတွက် တူညီသော tracker snapshot မှ branchနှစ်ခုစမ်းသည်—တစ်ခုမှာ ထို pair ကို accept၊နောက်တစ်ခုမှာ ထို frame recovery ကို defer လုပ်ပြီး နှစ်ခုလုံးကို originalV74 controller ဖြင့် phaseအဆုံးအထိ ဆက် run သည်။ Train branch များသည် prefix boundary တွင် ရပ်သည်။ Validation suffix ရလဒ်သည် training label ထဲ မဝင်ပါ။</p><pre>Safe1 requires:
  Clean same person + compatible/no previous native target ID
  Target absent under defer, recovered under accept
  Full-phase FN lower
  No GT person has more ID switches
  FP/Frag not higher; IDF1 not lower

Loss = balancedBCE_safe +0.5 balancedBCE_defer-risk
Unknown labels are masked; they are not invented as identity negatives.</pre><p>Single-action outcome labels က multiple recovery actions ကို closed-loop run လုပ်သည့်အခါ safety ကို အာမမခံပါ။ ထို့ကြောင့် final comparison ကို full sequence automatic run ဖြင့် စစ်ထားသည်။</p>
<h2>၄။ Backpropagation နှင့် validation selection</h2><p>60epochs၊3seeds၊AdamW lr0.001၊batch64၊gradient clipping5 သုံးသည်။ Scaler ကို labelled training rows မှသာတွက်သည်။ Fixed0.80/0.20 thresholds မှာ knownsafe≥1၊knownunsafe0၊knownrisk0 ဖြစ်သော checkpoints ထဲမှ validation balancedBCE အနည်းဆုံးကို ရွေးသည်။ မရှိလျှင် reject-all epoch0 ဖြစ်သည်။ Final09/13 metrics ကို model ရွေးဖို့ မသုံးပါ။</p>'''+table(trainingrows,['seed','epoch','reject_all','updates','train_rows','val_rows','val_safe','val_unsafe','val_risk','joint_val_safe'])+'''<p>joint_val_safe သည် ထို example ကို originalV74 gate နှင့် newveto နှစ်ခုလုံးက လက်ခံသော knownsafe အရေအတွက် ဖြစ်သည်။ Singleton gate compatibility ဖြစ်ပြီး actual graph ranking/closed-loop success ကို အာမမခံပါ။ OldV74 seed01/03 က reject-all fallback ဖြစ်နေသဖြင့် ဒီ experiment သည် အဲဒီ seeds တွင် recoveryအသစ် မဖွင့်နိုင်ပါ။</p><img src="training.png" alt="Training and validation checkpoint selection">
<h2>၅။ V71/V74/newveto full tracking comparison</h2>'''+table(means,['arm']+KEYS)+'''<img src="comparison.png" alt="All tracking metrics"><p>ဇယားသည်09/13 native combined metrics ကို seed3ခုအလိုက် mean ယူထားသည်။ IDF1/HOTA ကို frame chunks ရိုးရိုးပျမ်းမျှ မယူပါ။ Seeds အားလုံးကို ဖော်ပြပြီး “best seed” တစ်ခုတည်း မရွေးပါ။</p>'''+table(delta,['reference','seed']+KEYS)+'''<pre>'''+html.escape(json.dumps(goals,indent=2))+'''</pre><div class="box warn"><p><b>ဤ run တွင် selectedepochs0/0/0 ဖြစ်သည်။</b> Seed3ခုလုံးကို60epochs တကယ် train လုပ်ထားသော်လည်း trained checkpoint တစ်ခုမှ safety/acceptance rule မဖြတ်ပါ။ Final tracking row သည် reject-all fallback ဖြစ်၍ V71 နှင့် output/metrics တူနေခြင်းဖြစ်သည်။ ဒါကို learned-veto model အောင်မြင်သွားခြင်း သို့မဟုတ် FN ပြဿနာဖြေရှင်းပြီးခြင်းဟု မဆိုရပါ။</p></div>
<h2>၅က။ Loss လျော့ပေမယ့် ဘာကြောင့် checkpoint မရွေးနိုင်သလဲ?</h2>'''+table(diagrows,['seed','min_BCE_epoch','min_BCE','epoch60_BCE','safe_accepted','unsafe_accepted','risk_accepted','joint_unsafe'])+'''<p>Validation balancedBCE အနည်းဆုံး trained epochs တွင် safe2ခုကို လက်ခံနိုင်သော်လည်း unsafe/no-full-benefit8–10ခုကိုပါ လက်ခံနေသည်။ Epoch60အထိ ဆက် train သောအခါ validation loss သုံးခုလုံး ပြန်တက်သည်။ ဒီ tested setting တွင် epoch ပိုများခြင်းက generalization ပိုကောင်းစေသည်ဟု မပြောနိုင်ပါ။ Unsafe နှင့် risk counts သည် ထပ်နေနိုင်သဖြင့် ပေါင်း၍ unique errors ဟု မယူပါနှင့်။</p><p>ဒီ table နှင့် diagnostic weights ကို သိမ်းရန် မူလ seed/optimizer/dataအတိုင်း exact reproducibility replay တစ်ကြိမ်ပြုလုပ်ထားသည်။ Epoch61တိုးခြင်း သို့မဟုတ် training continuation မဟုတ်ပါ။ All61 epoch histories တိတိကျကျ တူကြောင်းစစ်ပြီး original selected weights ကို မပြောင်းထားပါ။ Diagnostic minimum-BCE/epoch60 weights သည် tracking အတွက် မရွေး၊မစမ်းထားသော trained artifacts သာ ဖြစ်သည်။</p><p>တွေ့ရှိချက်သည် “ဒီ30features၊ဒီlabels၊ဒီthresholdsနဲ့ model က validation safety rule ကို မဖြတ်နိုင်သေး” ဟူ၍သာ ဖြစ်သည်။ Architecture မဖြစ်နိုင်ကြောင်း သို့မဟုတ် raw data ပိုများခြင်း ဘယ်တော့မှအသုံးမဝင်ကြောင်း သက်သေမဟုတ်ပါ။ နောက်တိုးတက်မှုအတွက် box/crop ambiguity ကို ပိုမြင်နိုင်သော GT-free temporal/context signals ကို စဉ်းစားရန် လိုပါသည်။</p>
<h2>၆။ Action counts နှင့် switch-event audit</h2>'''+table(actioncounts,['seed','arm','accepted_actions','native_switch_at_action'])+'''<p>V74 နှိုင်းရာ native switch အသစ်များ:</p>'''+table(extras,['seed','sequence','original_frame','GT'])+'''<p>V74 နှိုင်းရာ ပျောက်သွားသော native switches:</p>'''+table(avoided,['seed','sequence','original_frame','GT'])+'''<p>These are final diagnostics only; no retraining/threshold changes are made from this table. Veto ကြောင့် history/birthIDs ပြောင်းနိုင်သဖြင့် event ကို(scene,frame,GT)ဖြင့် နှိုင်းထားသည်။ IDSW ရေတွက်မှုလျော့ခြင်းသည် output မထုတ်တော့သောကြောင့်လည်း ဖြစ်နိုင်၍ FN/IDF1/HOTA/FP/Frag ကို တစ်ပြိုင်တည်းဖတ်ရသည်။</p>
<h2>၇။ Final research အတွက် အဓိပ္ပာယ်</h2><div class="box warn"><p>New model train လုပ်နိုင်ခြင်းနှင့် tracking metric တိုးခြင်းကို ခွဲပြထားသည်။ Requested goal နှင့် full-quality flags ကို ဖြတ်/မဖြတ်အတိုင်းသာ တင်ပြပါ။09/13 သည် ယခင်သုံးထားသော development scenes ဖြစ်သဖြင့် independent generalization သို့မဟုတ် “best model” အဖြစ် မဆိုရပါ။ Validation ကို iterative experiments အတွင်း ပြန်သုံးထားသည်။ Confidence intervals မတွက်ထားပါ။</p><p>မတိုးတက်လျှင် ဒီ experiment ကို negative result အဖြစ် ထားပြီး မူလ validated baseline ကို ထိန်းပါ။ Report မှ ရလဒ်မကောင်းသည့် seeds/checkpoints ကို မဖယ်ထားပါ။</p></div>
<h2>၈။ Artifacts</h2><ul>'''+''.join(f'<li><a href="{file}">{title}</a></li>' for file,title in [('summary.json','Full summary and all seed results'),('training_diagnostic_summary.json','Why trained checkpoints fail validation'),('training_diagnostics/s20261202/diagnostic_min_validation_loss.pt','Seed2 trained minimum-BCE weights — diagnostic only'),('training_diagnostics/s20261202/trained_epoch60.pt','Seed2 actual epoch60 weights — diagnostic only'),('training_diagnostics/s20261202/validation_predictions.csv','Seed2 diagnostic validation predictions'),('means.csv','Tracking means'),('paired_deltas.csv','All paired seed changes'),('data_stats.json','Training/selection label counts'),('extra_metadata.json','Mined contexts and phase/category labels'),('labels.json','Original + continuation supervision'),('selection_stats.json','Deterministic mining counts'),('plan.json','Frozen experiment protocol'),('policy_tests.json','Veto gate unit checks'),('replay_checks.json','Original V71/V74 exact parity'),('tracking/validation_development_half/independent_identity.csv','Independent global IDTP checks'),('../../safe_recovery_enrichment_v74/results/report_my.html','Unchanged V74 reference')])+'''</ul></main></html>''';(b.OUT/'report_my.html').write_text(h);print(json.dumps(summary,indent=2));print('REPORT COMPLETE',flush=True)
if __name__=='__main__':main()
