from pathlib import Path
import os,json,csv,statistics,html,collections
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mpl-v64')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';ARMS=['control','candidate_frozen','replay_head','learned_relink'];NAMES=['Epoch4 control','Candidates + frozen MLP','Candidates + replay-trained head','Candidates + re-link-trained head'];METRICS=['IDF1','HOTA','FP','FN','IDSW','Frag'];COLORS=['#304e65','#bf9c68','#8b83b7','#148c83']
def read(p):
 with p.open() as h:return list(csv.DictReader(h))
def main():
 p=json.loads((OUT/'plan.json').read_text());inventory=json.loads((OUT/'inventory.json').read_text());rows=read(OUT/'tracking/validation_development_half/metrics.csv');combined=[r for r in rows if r['sequence']=='COMBINED_SEQ'];audit=json.loads((OUT/'audit_summary.json').read_text());training=[json.loads(f.read_text()) for f in sorted((OUT/'models').glob('*/s*/summary.json'))];means=[];checks={}
 for arm in ARMS:
  rr=[r for r in combined if r['variant'].startswith(arm+'_s')];assert len(rr)==3;means.append(dict(arm=arm,**{k:statistics.mean(float(r[k]) for r in rr) for k in METRICS}))
 for arm in ARMS[1:]:
  per={}
  for seed in p['seeds']:
   r=next(r for r in combined if r['variant']==f'{arm}_s{seed}');b=next(r for r in combined if r['variant']==f'control_s{seed}');d={k:float(r[k])-float(b[k]) for k in METRICS};per[str(seed)]=dict(delta=d,core_pass=d['FN']<=0 and d['IDSW']<=0,quality_pass=d['FN']<=0 and d['IDSW']<=0 and d['IDF1']>=-1e-9 and d['HOTA']>=-1e-9)
  strict_FN=next(r for r in means if r['arm']==arm)['FN']<means[0]['FN'];seqsafe=all(int(r['IDSW'])<=int(next(b for b in rows if b['variant']==r['variant'].replace(arm+'_s','control_s',1) and b['sequence']==r['sequence'])['IDSW']) for r in rows if r['variant'].startswith(arm+'_s') and r['sequence']!='COMBINED_SEQ');checks[arm]=dict(per_seed=per,core_goal=strict_FN and all(q['core_pass'] for q in per.values()),full_quality=strict_FN and all(q['quality_pass'] for q in per.values()),per_scene_IDSW_not_worse=seqsafe)
 eligible=[r for r in means[1:] if checks[r['arm']]['full_quality']];candidate=min(eligible,key=lambda r:(r['FN'],-r['HOTA'],-r['IDF1']))['arm'] if eligible else None
 summary=dict(means=means,checks=checks,development_candidate=candidate,training=training,inventory=inventory,audit=audit,scope='09/13alreadyseendevelopment636frames,3seeds. Noindependentconfirmation. Newheadtrainedonly04/05/11;selectionlater04/05/11. NormalV31/E4/OSNetfrozen. TrainingrolloutdetectornotE4.',claim='Allarmsreported; no retuneaftermetrics. Stagechangesfuturecompetition,notguaranteedIDcontinuity. QueryCEisnottrackingperformance.');(OUT/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
 with (OUT/'seed_means.csv').open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(means[0]));w.writeheader();w.writerows(means)
 fig,axes=plt.subplots(2,3,figsize=(14,7.4),layout='constrained')
 for ax,k in zip(axes.flat,METRICS):
  vv=[r[k] for r in means];ax.bar(range(4),vv,color=COLORS);ax.set_xticks(range(4),['E4','Gate+frozen','Gate+replay','Gate+learned'],fontsize=8);ax.set_title(k+(' ↑' if k in ['IDF1','HOTA'] else ' ↓'));ax.set_ylim(0,max(vv)*1.18);ax.spines[['top','right']].set_visible(False)
  for i,v in enumerate(vv):ax.text(i,v+max(vv)*.02,f'{v:,.3f}' if k in ['IDF1','HOTA'] else f'{v:,.1f}',ha='center',fontsize=9)
 fig.suptitle('V64 · Candidate eligibility + learned ID re-linking\nSame epoch4 detections / frozen normal V31 · Three-seed means · Reused development',fontsize=14);fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
 for arm,ax in zip(['replay_head','learned_relink'],axes):
  for r in training:
   if r['arm']!=arm:continue
   hh=read(OUT/'models'/arm/f's{r["seed"]}'/'epochs.csv');ax.plot([int(x['epoch']) for x in hh],[float(x['selection_objective']) for x in hh],label=str(r['seed']));ax.scatter([r['best_epoch']],[r['best']['selection_objective']],s=45)
  ax.set_title(arm);ax.set_xlabel('Epoch');ax.set_ylabel('Selection objective (CE) ↓');ax.legend(fontsize=8)
 fig.suptitle('Checkpoint selection: 0.5 original macro CE + 0.5 relink macro CE\n04/05/11 later windows only; epoch0 eligible; not tracking metrics',fontsize=12);fig.savefig(OUT/'training.png',dpi=160);plt.close(fig)
 events=json.loads((OUT/'relink_audit.json').read_text());examples=[]
 for label in ['same_person','wrong_person','uncertain']:
  rr=sorted([r for r in events if r['identity_label']==label and r['variant'].startswith('learned_relink_s')],key=lambda r:(r['sequence'],r['original_frame'],r['track_id'],r['seed']))
  if not rr:continue
  r=rr[len(rr)//2];pastframe,pastbox=r['source_recent'][-1];entry=next(e for e in p['inputs'] if e['seed']==r['seed'] and e['sequence']==r['sequence']);origpast=entry['info']['first_original_frame']+pastframe-1;fig,axes=plt.subplots(1,2,figsize=(10,5),layout='constrained')
  for ax,orig,box,title in [(axes[0],origpast,pastbox,f'Past observation · frame {origpast}'),(axes[1],r['original_frame'],r['det_box'],f'Re-link output · frame {r["original_frame"]}')]:
   path=Path('/Users/yaminmyataung/Downloads/MOT17/train')/r['sequence']/'img1'/f'{orig:06d}.jpg';im=np.asarray(Image.open(path).convert('RGB'));hh,ww=im.shape[:2];x0=max(0,int(box[0])-90);x1=min(ww,int(box[2])+90);y0=max(0,int(box[1])-70);y1=min(hh,int(box[3])+70);ax.imshow(im[y0:y1,x0:x1],extent=[x0,x1,y1,y0]);ax.add_patch(Rectangle((box[0],box[1]),box[2]-box[0],box[3]-box[1],fill=False,lw=2,color='#dba134'));ax.set_xlim(x0,x1);ax.set_ylim(y1,y0);ax.axis('off');ax.set_title(title,fontsize=11)
  fig.suptitle(f'Learned re-link · {label} · {r["native_status"]}\n{r["sequence"]} · T{r["track_id"]} · gap {r["gap"]} · seed {r["seed"]}',fontsize=12);file=f'example_{label}.png';fig.savefig(OUT/file,dpi=140);plt.close(fig);examples.append(dict(file=file,event=r))
 (OUT/'examples.json').write_text(json.dumps(examples,indent=2,ensure_ascii=False))
 def resulttable():
  h='<table><tr><th>နည်းလမ်း</th>'+''.join(f'<th>{k}</th>' for k in METRICS)+'</tr>'
  for name,r in zip(NAMES,means):h+=f'<tr><td>{name}</td>'+''.join(f'<td>{r[k]:,.3f}</td>' for k in METRICS)+'</tr>'
  return h+'</table>'
 invtable='<table><tr><th>Phase</th><th>Scene</th><th>Queries</th><th>Positive</th><th>No match</th><th>Mixed</th></tr>'
 for x in inventory:invtable+=f'<tr><td>{x["phase"]}</td><td>{x["scene"]}</td><td>{x["queries"]}</td><td>{x["stats"].get("added_positive",0)}</td><td>{x["stats"].get("added_no_match",0)}</td><td>{x["stats"].get("added_mixed",0)}</td></tr>'
 invtable+='</table>';trtable='<table><tr><th>Head</th><th>Seed</th><th>Selected epoch</th><th>Initial CE objective</th><th>Selected CE objective</th><th>Selected weights changed?</th></tr>'
 for r in training:trtable+=f'<tr><td>{r["arm"]}</td><td>{r["seed"]}</td><td>{r["best_epoch"]}</td><td>{r["initial"]["selection_objective"]:.5f}</td><td>{r["best"]["selection_objective"]:.5f}</td><td>{r["selected_weights_changed"]}</td></tr>'
 trtable+='</table>';verdict=f'{candidate} သည် predeclared per-seed full-quality စည်းကမ်းကို ပြည့်မီသော development candidate ဖြစ်သည်။ Independent confirmation မရှိသေးပါ။' if candidate else 'စမ်းသပ်မှုများထဲတွင် FN လျော့ပြီး seed တစ်ခုစီ၏ IDSW မတိုး၊ IDF1/HOTA မကျသော စည်းကမ်းအားလုံးကို ပြည့်မီသည့် candidate မရှိပါ။ မူလ epoch4 control ကို ဆက်ထားသင့်သည်။'
 h='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V64 — Learned ID re-linking</title><style>body{font-family:"Myanmar Sangam MN","Noto Sans Myanmar",Arial,sans-serif;background:#edf3f5;color:#263e4a;line-height:1.95;margin:0}main{max-width:1150px;margin:auto;background:white;padding:32px}h1{font-size:30px}h2{margin-top:36px}.box{padding:20px;background:#e6f4ed;border-left:5px solid #16877f}.warn{background:#fff2df;border-color:#c7964f}img{width:100%;margin:18px 0}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px;border-bottom:1px solid #dce6eb;text-align:left}th{background:#edf4f6}pre{padding:20px;background:#f1f6f8;overflow:auto;line-height:1.8}a{color:#087d83}</style><main><p>2026-12-13 · V64 · Backprop-trained re-link head</p><h1>Candidate eligibility + Learned ID re-linking</h1><div class="box"><b>စမ်းသပ်ပြီးသော ရလဒ်</b><p>'''+verdict+'''</p></div><h2>၁။ Epoch4 နှင့် နှိုင်းယှဉ်မှု</h2><div class="scroll">'''+resulttable()+'''</div><img src="comparison.png" alt="Six tracking metrics"><p>MOT17-09/13 already-seen development windows 636 frames မှ seed သုံးခု ပျမ်းမျှ ဖြစ်သည်။ IDF1/HOTA မြင့်လေကောင်း၊ FP/FN/IDSW/Frag နည်းလေကောင်း။ Counts သည် person-frame / metric events ဖြစ်ပြီး unique လူအရေအတွက် မဟုတ်ပါ။</p><div class="box warn"><b>ဒီ experiment မှာ အမှန်တကယ် ဘာကောင်း/ဘာဆိုးလာသလဲ?</b><p>Candidate frozen နှင့် learned re-link နှစ်မျိုးလုံးက mean FN ကို 104 person-frames လျော့စေသည်။ Learned head က frozen head ထက် FN ထပ်မလျော့ဘဲ FP ပျမ်းမျှ 16 နှင့် IDSW 1 ထပ်တိုးသည်။ Learned arm ၏ seed အလိုက် IDSW change သည် +3၊ +6၊ −5 ဖြစ်၍ mean HOTA အနည်းငယ်တက်ခြင်းတစ်ခုတည်းဖြင့် solution ဟု မရွေးနိုင်ပါ။</p><p>Learned arm လက်ခံသော re-links 306 ခုကို သုံး seeds ပေါင်းစစ်လျှင် current-frame native TP 59၊ FP 234၊ ignored 13 ရှိသည်။ Identity evidence အရ same-person 23၊ wrong-person 2၊ uncertain 281 ဖြစ်သည်။ Unknown ကို wrong-person / background ဟု မယူဆပါ။ ဒီ current-frame counts သည် နောက် frames ပါဝင်သော net FN/FP change နှင့် မတူပါ။</p><p>Training queries အသစ်မှာ positive 33၊ no-match 4၊ mixed-person query 0 ဖြစ်သည်။ မူလ data ကို ထိန်းထားသော်လည်း new residual-stage ambiguity examples နည်းနေခြင်းနှင့် training-detector mismatch တို့သည် ဖြစ်နိုင်သော ကန့်သတ်ချက်များဖြစ်ပြီး အမှားအားလုံး၏ causal reason ကို သီးခြားသက်သေမပြထားပါ။</p></div><h2>၂။ ဘာအသစ် ထည့်သလဲ?</h2><pre>Fixed epoch4 YOLO detections + fixed OSNet appearance
            ↓
Frozen original V31 matching
high → low → K4 recovery → tentative confirmation
            ↓ only unused boxes / unused lost IDs
Candidate eligibility (GT-free, fixed rules)
  lost gap 1–15, valid gallery, ≥2 observations
  XY Mahalanobis ≤9.21034; EMA + last-high cosine ≥0.70
  size ratios 0.5–2.0; no duplicate with emitted box IoU ≥0.70
            ↓
Separate learned re-link MLP (1,330 parameters)
  pair features 18 → 32 ReLU → 16 ReLU → 1
  query features 9 → 16 ReLU → no-match score
            ↓
positive net reward + one-to-one assignment
  ├─ re-use old ID, output current frame
  └─ unmatched: remain lost / original lifecycle continues</pre><p>ဒီ stage သည် hard IoU gate တစ်ခုတည်းအစား appearance / uncertainty / size ဖြင့် candidate ကို စဉ်းစားခွင့်ပေးသည်။ Candidate ဖြစ်ခြင်းက လူတူကြောင်း အာမမခံပါ။ Original outputs က box ရယူခွင့်ကို အရင်ရသည်။ သို့သော် recovered track များက နောက် frames ၏ competition ကို ပြောင်းနိုင်သည်။ ID အသစ်မစ၊ နောက်ကြောင်းပြန် output မဖြည့်ပါ။ Re-link stage က gallery ကို မပြောင်းဘဲ နောက် normal high update တွင်သာ မူလ rule အတိုင်း ပြောင်းသည်။</p>
<h2>၃။ Backpropagation က ဘယ်နေရာကို သင်သလဲ?</h2><pre>r_ij = log(cosine_EMA / 0.8) + MLP_pair(p_ij) − MLP_no_match(q_i)
candidate logit s_ij = log(cosine_EMA / 0.8) + MLP_pair(p_ij)
no-match logit n_i = MLP_no_match(q_i)

L_i = log( exp(n_i) + Σ_known exp(s_ij) )
      − { log Σ_positive exp(s_ij), if a positive candidate exists
          n_i, otherwise }

loss.backward() → gradients → clip(norm ≤5) → AdamW.step()</pre><p>Training loss သည် listwise cross entropy ဖြစ်ပြီး same-person candidate သို့မဟုတ် no-match ရွေးချယ်မှုကို သင်သည်။ Unknown target labels ကို loss မှ mask လုပ်သည်။ Inference တွင် sigmoid ≥0.5 rule မသုံးဘဲ no-match နှင့် နှိုင်းယှဉ်သော positive net reward ကို သုံးသည်။ Candidate rows/columns ကို own Hungarian assignment ဖြင့် တစ်ခုချင်းချိတ်သည်။ YOLO၊ OSNet နှင့် မူလ normal V31 parameters မပြောင်းပါ။ သီးခြား re-link head 1,330 parameters ကို backprop ဖြင့် train လုပ်သည်။</p>
<h2>၄။ Data နှင့် controls</h2><div class="scroll">'''+invtable+'''</div><p>New queries သည် first-half 04/05/11 training scenes မှ ဖြစ်သည်။ Last-two observed boxes + latest gallery owner agreement ရှိမှ source label သတ်မှတ်သည်။ Current GT person ရှိပြီး eligible candidate owners အားလုံး သိမှ no-match ကို သတ်မှတ်သည်။ Source မသေချာသော cases ကို အတင်း same/different label မပေးပါ။ New mixed-person / no-match examples နည်းလျှင် model ၏ ambiguity learning အကန့်အသတ် ဖြစ်သည်။ Existing full 20,192 training queries ကို epoch တစ်ခုစီတွင် ထိန်းထားသည်။ Base dataset ၏ legacy ownership labels နှင့် new strict labels သည် တူညီသော label protocol မဟုတ်ကြောင်း သတိပြုပါ။</p><ul><li><b>Control:</b> မူလ epoch4 + normal V31။</li><li><b>Candidate frozen:</b> Stage အသစ်ထည့်၊ re-link scoring အတွက် မူလ frozen V31 သုံး။</li><li><b>Replay head:</b> သီးခြား head ကို original data extra draws ဖြင့် train။</li><li><b>Learned re-link:</b> တူညီသော training budget ဖြင့် extras ကို new re-link queries သုံး။</li></ul><p>Training 10 epochs၊ lr 0.0001၊ batch 128၊ seeds သုံးခု။ Extras = min(2019, 4 × new training queries) ဖြစ်သည်။ နှစ်ဖက်လုံး original queries အားလုံးကို တူညီသော permutation နှင့် ထည့်ပြီး updates အရေအတွက် တူသည်။ Original scaler ကို freeze လုပ်ထားသည်။</p>
<h2>၅။ Early stopping / checkpoint selection</h2><div class="scroll">'''+trtable+'''</div><img src="training.png" alt="Actual learning curves"><p>Selection objective = 0.5 × original selection scene-macro CE + 0.5 × new re-link selection scene-macro CE ဖြစ်သည်။ Later 04/05/11 windows ကိုသာ သုံးပြီး epoch0 ကိုပါ candidate အဖြစ် ထည့်သည်။ New selection queries မရသော scene ရှိလျှင် inventory တွင် ပြထားပြီး new macroCE မှ ဖယ်ထားသည်။ Epoch0 ရွေးခံရပါက training ကို တကယ်လုပ်ထားပေမယ့် selected weights က မူလအတိုင်းပင် ဖြစ်သည်။ CE လျော့ခြင်းကို tracking improvement ဟု မယူဆပါ။ 09/13 metrics မကြည့်မီ checkpoints ကို သိမ်းထားသည်။</p>
<h2>၆။ Accepted re-links ကို GT ဖြင့် နောက်မှ စစ်ခြင်း</h2><pre>'''+html.escape(json.dumps(audit,indent=2))+'''</pre><p>Native TP ဖြစ်ခြင်းက source ID continuity မှန်ကြောင်း မအာမခံပါ။ Same-person / wrong-person labels သည် past observations + gallery ownership နှင့် current clean detection owner နှိုင်းယှဉ်မှုဖြစ်သည်။ Unknown source ကို wrong-person ဟု မသတ်မှတ်ပါ။ Current re-link frame IDSW counts သည် whole-video IDSW delta ၏ causal attribution မဟုတ်ပါ။</p>'''
 for e in examples:
  r=e['event'];h+=f'<img src="{e["file"]}" alt="Actual re-link example"><p>Offline label: {r["identity_label"]}; native status: {r["native_status"]}; source GT: {r["strict_source_GT"]}; target GT: {r["target_GT"]}; reward {r["net_reward"]:.4f}. Illustrative example သာဖြစ်သည်။</p>'
 h+='''<h2>၇။ မူလ FN/IDSW goal ကို ပြည့်မီသလား?</h2><pre>'''+html.escape(json.dumps(checks,indent=2))+'''</pre><p>Mean FN လျော့ပြီး seed တစ်ခုစီ၏ FN/IDSW မတိုးရန် လိုသည်။ Full-quality rule တွင် seed တစ်ခုစီ IDF1/HOTA မကျရန်ပါ လိုသည်။ Per-scene IDSW ကိုလည်း သီးခြားပြထားသည်။ Metric ကြည့်ပြီး gate/threshold/epochs ကို ပြန်ရွေးမထားပါ။</p>
<h2>၈။ ကန့်သတ်ချက်နှင့် အဓိပ္ပာယ်</h2><div class="box warn"><p>Training/selection rollouts သည် existing detector cache မှ ဖြစ်ပြီး Epoch4 detector cache မဟုတ်ပါ။ Evaluation တွင် Epoch4 boxes / OSNet ကို တူညီစွာ သုံးသော်လည်း training–evaluation feature distribution mismatch ကို ဒီစမ်းသပ်မှုက မခွဲထုတ်နိုင်ပါ။ 04/05/11 later windows နှင့် 09/13 သည် ယခင်က ကြည့်ပြီးသား development data ဖြစ်သည်။ Temporal split ဖြစ်ပြီး identity-disjoint validation မဟုတ်ပါ။ Independent confirmation မရှိသေးပါ။</p><p>Candidate eligibility ဖြတ်သော်လည်း လူမှားနိုင်သည်။ လက်ရှိ source-label uncertainty နှင့် mixed negatives အရေအတွက်ကို နောက် training အတွက် ဆန်းစစ်ရမည်။ ပို train လုပ်ခြင်းတစ်ခုတည်းက performance တိုးမည်ဟု အာမမခံပါ။</p></div><p>Module-off replay သည် original tracker နှင့် archived E4 files ခြောက်ခုလုံး exact ဖြစ်ကြောင်း စစ်ထားသည်။ Unit tests 9 ခု၊ observer/plain replay၊ gradient flow၊ frozen scalers / normal weights နှင့် native / independent identity evaluation ကို စစ်ထားသည်။</p><ul><li><a href="summary.json">Full summary / constraints / selected checkpoints</a> · <a href="seed_means.csv">Mean metrics CSV</a> · <a href="tracking/validation_development_half/metrics.csv">Per-seed / per-scene native metrics</a></li><li><a href="inventory.json">Training/selection query inventory</a> · <a href="query_audit.json">Offline query labels</a> · <a href="plan.json">Locked protocol</a></li><li><a href="relink_audit.json">Re-link source/target audit</a> · <a href="audit_summary.json">Re-link audit counts</a> · <a href="replay_checks.json">Exact baseline checks</a></li><li><a href="../../epoch4_lost_id_audit_v63/results/report_my.html">Previous FN + lost-ID audit</a></li></ul></main></html>'''
 (OUT/'report_my.html').write_text(h);print(json.dumps(dict(means=means,checks=checks,development_candidate=candidate),indent=2));print('REPORT COMPLETE')
if __name__=='__main__':main()
