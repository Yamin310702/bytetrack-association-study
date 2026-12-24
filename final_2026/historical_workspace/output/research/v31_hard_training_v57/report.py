from pathlib import Path
import csv,json,statistics,os,html
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/matplotlib-v57')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
def read(p):
 with p.open(newline='') as h:return list(csv.DictReader(h))
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def main():
 rows=read(OUT/'tracking/validation_development_half/combined_metrics.csv');arms=['original','replay_control','hard_replay'];metrics=['IDF1','HOTA','FP','FN','IDSW','Frag'];names=['Original V31','Fine-tune control','Hard-case fine-tune'];means=[]
 for arm in arms:
  rr=[r for r in rows if r['variant'].startswith(arm+'_s')];assert len(rr)==3;means.append(dict(arm=arm,**{m:statistics.mean(float(r[m]) for r in rr) for m in metrics}))
 with (OUT/'seed_means.csv').open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(means[0]));w.writeheader();w.writerows(means)
 coll=json.loads((OUT/'collection.json').read_text());models=[]
 for arm in arms[1:]:
  for seed in [20261201,20261202,20261203]:
   r=json.loads((OUT/'models'/arm/f's{seed}'/'summary.json').read_text());assert r['executed_weights_changed'] and all(x>0 for x in r['gradient_max'].values()) and r['all_original_each_epoch'];models.append(r)
 original,control,hard=means;delta={m:hard[m]-original[m] for m in metrics};paired={m:hard[m]-control[m] for m in metrics}
 verdict='MOT development တွင် hard-case fine-tune သည် မူလ V31 နှင့် replay control နှစ်ခုလုံးထက် ပျမ်းမျှ IDF1 / HOTA တိုးတက်သည်။ သို့သော် seed သုံးခုလုံး တက်ခြင်း မဟုတ်သလို independent validation လည်း မဟုတ်ပါ။' if all(delta[m]>0 and paired[m]>0 for m in ['IDF1','HOTA']) else 'တသမတ်တည်း ပိုကောင်းကြောင်း မတွေ့သေးပါ။ မူလ V31 ကို reference ထားပြီး metric trade-offs နှင့် matched replay control ကို ဆက်ဖော်ပြပါ။'
 save(OUT/'summary.json',dict(training_runs=6,original_queries=20192,new_hard_queries=coll['queries'],new_images=0,means=means,hard_minus_original=delta,hard_minus_replay_control=paired,decision=verdict,independent_test=False,selected_epochs=[dict(arm=r['arm'],seed=r['seed'],epoch=r['best_epoch']) for r in models]))
 fig,axs=plt.subplots(2,3,figsize=(12,7),layout='constrained');colors=['#27445b','#c39a59','#168e83']
 for ax,m in zip(axs.flat,metrics):
  vals=[r[m] for r in means];ax.bar(range(3),vals,color=colors);ax.set_xticks(range(3),['V31','Replay control','Hard cases'],fontsize=9);ax.set_title(m+(' ↑' if m in ['IDF1','HOTA'] else ' ↓'));ax.set_ylim(0,max(vals)*1.18);ax.spines[['top','right']].set_visible(False)
  for i,v in enumerate(vals):ax.text(i,v+max(vals)*.02,f'{v:.3f}' if m in ['IDF1','HOTA'] else f'{v:.1f}',ha='center',fontsize=9)
 fig.suptitle('V57 · Warm-start V31, preserve all original training contexts\nThree-seed means · Reused MOT development, not independent test',fontsize=14);fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
 fig,axs=plt.subplots(1,3,figsize=(12,3.4),layout='constrained')
 for ax,seed in zip(axs,[20261201,20261202,20261203]):
  for arm,color in zip(arms[1:],colors[1:]):
   rr=read(OUT/'models'/arm/f's{seed}'/'epochs.csv');ax.plot([int(r['epoch']) for r in rr],[float(r['scene_CE']) for r in rr],label=arm,color=color)
  ax.set_title(f'Seed {seed}');ax.set_xlabel('Epoch');ax.set_ylabel('Selection scene-balanced CE');ax.legend(fontsize=8)
 fig.savefig(OUT/'selection_loss.png',dpi=160);plt.close(fig)
 table='<table><tr><th>Model</th>'+''.join(f'<th>{m}</th>' for m in metrics)+'</tr>'
 for name,r in zip(names,means):table+=f'<tr><td>{name}</td>'+''.join(f'<td>{r[m]:,.3f}</td>' for m in metrics)+'</tr>'
 table+='</table>'
 modeltable='<table><tr><th>Arm</th><th>Seed</th><th>Selected epoch</th><th>Updates</th><th>Selected weights changed</th></tr>'
 for r in models:modeltable+=f'<tr><td>{r["arm"]}</td><td>{r["seed"]}</td><td>{r["best_epoch"]}</td><td>{r["updates"]}</td><td>{r["selected_weights_changed"]}</td></tr>'
 modeltable+='</table>'
 text='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V57 — V31 hard-case training</title><style>body{font-family:"Myanmar Sangam MN","Noto Sans Myanmar",Arial,sans-serif;color:#233c4b;line-height:1.95;background:#edf3f6;margin:0}main{max-width:1050px;margin:auto;background:white;padding:32px}h2{margin-top:36px}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px;border-bottom:1px solid #d9e5eb;text-align:left}th{background:#edf5f7}img{width:100%}.box{padding:18px;background:#e8f4ef;border-left:5px solid #168e83}pre{background:#f2f6f8;padding:20px;overflow:auto;line-height:1.7}a{color:#087b82}.scroll{overflow:auto}.small{font-size:13px;color:#59707c}</style><main><p>2026-12-12 · V57 · Own MLP training</p><h1>V31 ကို hard cases ဖြင့် ပြန်လေ့ကျင့်ခြင်း</h1>
<div class="box"><b>အမှန်တကယ် train လုပ်ပြီးပါပြီ။</b><p>V31 weights မှ စပြီး ကိုယ်ပိုင် association MLP ၏ parameters 1,330 လုံးကို backpropagation ဖြင့် update လုပ်ထားသည်။ Detector နှင့် OSNet ကို ဤစမ်းသပ်မှုတွင် freeze ထားသည်။ Seeds သုံးခု × training arms နှစ်ခု = training runs ခြောက်ခု ဖြစ်သည်။</p></div>
<h2>၁။ Training data ကို ဘယ်လိုစုထားသလဲ?</h2>
<p>MOT17-04/05/11 ၏ ပထမပိုင်း 1,393 frames ကိုသာ အသုံးပြုသည်။ Frozen V31 seeds သုံးခုဖြင့် GT မသုံးဘဲ tracking လုပ်ပြီး frame update ပြီးမှ GT နှင့် labels စစ်သည်။ Training အတွက် ပုံအသစ် သို့မဟုတ် လူအသစ် ရလာခြင်း မဟုတ်ဘဲ မူလ video မှ rollout contexts အသစ်များ ဖြစ်သည်။</p>
<p>Track ၏ အရင် history မှ လူ ID anchor ရနိုင်ပြီး appearance gallery ကလည်း ထိုလူနှင့် ကိုက်ညီမှ label သတ်မှတ်သည်။ GT-IoU ownership မရှင်းလင်းသော box ကို unknown အဖြစ်ထားသည်။ Candidate အားလုံး၏ owner သိပြီး source လူမပါမှ no-match label ထားသည်။ Track gallery ညစ်ညမ်းသွားပြီး owner မသေချာလျှင် အတင်း label မပေးပါ။ ဤ label စနစ်သည် conservative operational rule ဖြစ်ပြီး လူကိုယ်တိုင် စစ်ထားသည့် semantic ground truth မဟုတ်ပါ။</p>
'''+f'<p><b>အသစ်စုရသော unique contexts: {coll["queries"]}</b> · No-match: {coll["no_match"]} · Mixed-person: {coll["mixed"]}</p><pre>{html.escape(json.dumps(coll["kinds"],indent=2))}</pre>'+'''
<p>Scene / GT / stage / type / 30-frame block အလိုက် cap ထားပြီး မူလ data နှင့် exact duplicate မထည့်ပါ။ Observer ပါသော tracker နှင့် မပါသော tracker outputs ကို replay တိုင်း အတိအကျတူကြောင်း စစ်ထားသည်။</p>
<h2>၂။ မျှတသော control နှင့် training</h2>
<table><tr><th>Arm</th><th>Epoch တိုင်း ပါဝင်သည့် data</th></tr><tr><td>Replay control</td><td>မူလ 20,192 ခုလုံး + မူလ data မှ extra replay</td></tr><tr><td>Hard replay</td><td>မူလ 20,192 ခုလုံး + အသစ်စုထားသော hard contexts</td></tr></table>
<p>Arm နှစ်ခုတွင် warm-start seed၊ original scaler၊ learning rate 0.0001၊ AdamW၊ batch 128၊ epoch 20 နှင့် optimizer update အကြိမ်ရေ တူသည်။ Extra draws သည် မူလ data ၏ 10% သို့မဟုတ် hard pool ကို လေးကြိမ်ပြန်သုံးသော အရေအတွက်ထဲမှ နည်းသောအရေအတွက် ဖြစ်သည်။ Epoch တိုင်း မူလ contexts အားလုံး ပါသည်။ Unknown candidate labels ကို loss ထဲ မထည့်ပါ။</p>
<h2>၃။ Architecture နှင့် loss</h2><pre>Pair input (18) → Linear 32 → ReLU → Linear 16 → ReLU → Linear 1
Query input (9) → Linear 16 → ReLU → Linear 1 (no-match score)

candidate logit = log(EMA cosine / 0.8) + pair MLP score
no-match logit = query MLP score

Loss = logsumexp(all known candidate logits + no-match logit)
       − logsumexp(correct candidate logits)
       [no correct candidate → subtract no-match logit instead]

loss.backward() → gradient clipping (5) → AdamW.step()</pre>
<p>Pair inputs တွင် appearance similarity၊ IoU၊ relative position/size၊ detection score၊ gap၊ rival margins နှင့် Kalman uncertainty ပါသည်။ Query inputs သည် track တစ်ခု၏ gap၊ gallery age၊ candidate count၊ best similarity / IoU၊ ambiguity နှင့် uncertainty ကို ဖော်ပြသည်။ Inference တွင် GT မသုံးပါ။</p>
<h2>၄။ Checkpoint ရွေးပုံ</h2><p>မူလ train first halves နှင့် မထပ်သော MOT17-04/05/11 နောက်ပိုင်း development windows ၏ scene-balanced CE ကို သုံးသည်။ Epoch 0 ကိုလည်း ရွေးခွင့်ပေးထားသဖြင့် train လုပ်ပြီး ပိုဆိုးလျှင် မူလ V31 ကို ပြန်ရွေးနိုင်သည်။ 09/13 tracking metrics သို့ DanceTrack ကို checkpoint ရွေးရာတွင် မသုံးပါ။ Development scenes သည် ယခင်က စမ်းဖူးပြီးသားဖြစ်၍ independent validation မဟုတ်ပါ။ CE ရွေးချယ်မှုသည် whole-video tracking metric နှင့် မတူကြောင်း သတိပြုပါ။</p>
<img src="selection_loss.png" alt="Per-seed selection loss"><div class="scroll">'''+modeltable+'''</div>
<h2>၅။ Tracking ရလဒ်</h2><p>MOT17-09/13 ၏ reused development windows 636 frames တွင် same detections၊ OSNet၊ original IoU gates နှင့် K4 scope ကို သုံးထားသည်။ Sequence-combined metrics ကို အရင်တွက်ပြီး seed သုံးခု၏ ပျမ်းမျှယူသည်။ Count များတွင် ဒဿမပါခြင်းမှာ seed ပျမ်းမျှကြောင့် ဖြစ်သည်။ IDF1/HOTA မြင့်လေကောင်း၊ အခြား counts နည်းလေကောင်းသည်။</p><div class="scroll">'''+table+'''</div><img src="comparison.png" alt="Original and two fine-tuning controls">
<div class="box"><b>Evidence-based decision</b><p>'''+html.escape(verdict)+'''</p></div>
<p>ရလဒ်တက်ပါကလည်း မသုံးဖူးသော dataset တွင် အတည်ပြုပြီးဟု မဆိုလိုပါ။ Metric တစ်ခုတည်းကောင်းလာခြင်းကို အားလုံးကောင်းလာခြင်းဟု မယူဆပါနှင့်။ မူလနမူနာများ မပျောက်အောင် ထိန်းထားသော်လည်း old labels နှင့် အသစ် strict labels တွင် စည်းမျဉ်းကွာခြားမှု ရှိသေးသည်။ Conservative ownership စစ်ခြင်းက gallery-contaminated failure အများအပြားကို ဖယ်ထုတ်နိုင်သဖြင့် hard pool က error အားလုံးကို မကိုယ်စားပြုပါ။</p>
<h2>၆။ Evidence / model files</h2><ul><li><a href="summary.json">Summary and paired deltas</a> · <a href="seed_means.csv">Seed means</a> · <a href="tracking/validation_development_half/combined_metrics.csv">Raw seed metrics</a></li><li><a href="collection.json">Collection checks</a> · <a href="hard_audit.json">Per-case GT audit</a> · <a href="plan.json">Frozen plan</a> · <a href="inference_checks.json">Inference checks</a></li>'''
 for arm in arms[1:]:
  for seed in [20261201,20261202,20261203]:text+=f'<li><a href="models/{arm}/s{seed}/best.pt">{arm} · seed {seed} checkpoint</a> · <a href="models/{arm}/s{seed}/summary.json">training verification</a></li>'
 text+='</ul>'
 transfer=OUT/'tracking/observed_transfer/combined_metrics.csv'
 if transfer.exists():
  rr=read(transfer);tm=[];wins={}
  for arm in arms:
   a=[r for r in rr if r['variant'].startswith(arm+'_s')];assert len(a)==3;tm.append(dict(arm=arm,**{m:statistics.mean(float(r[m]) for r in a) for m in metrics}))
  for m in metrics:
   wins[m]=sum((float(next(r for r in rr if r['variant']==f'hard_replay_s{s}')[m])-float(next(r for r in rr if r['variant']==f'original_s{s}')[m]))*(1 if m in ['IDF1','HOTA'] else -1)>0 for s in [20261201,20261202,20261203])
  summary=json.loads((OUT/'summary.json').read_text());summary.update(observed_transfer_means=tm,observed_transfer_hard_minus_original={m:tm[2][m]-tm[0][m] for m in metrics},observed_transfer_seed_wins=wins,observed_transfer_is_post_MOT_diagnostic=True);save(OUT/'summary.json',summary)
  with (OUT/'transfer_seed_means.csv').open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(tm[0]));w.writeheader();w.writerows(tm)
  fig,axs=plt.subplots(2,3,figsize=(12,7),layout='constrained')
  for ax,m in zip(axs.flat,metrics):
   vals=[r[m] for r in tm];ax.bar(range(3),vals,color=colors);ax.set_xticks(range(3),['V31','Replay control','Hard cases'],fontsize=9);ax.set_title(m+(' ↑' if m in ['IDF1','HOTA'] else ' ↓'));ax.set_ylim(0,max(vals)*1.18);ax.spines[['top','right']].set_visible(False)
   for i,v in enumerate(vals):ax.text(i,v+max(vals)*.02,f'{v:.3f}' if m in ['IDF1','HOTA'] else f'{v:.1f}',ha='center',fontsize=9)
  fig.suptitle('DanceTrack 0001 / 0002 / 0006 · Already-observed stress diagnostic\nThree-seed means · No retraining or checkpoint reselection',fontsize=14);fig.savefig(OUT/'transfer_comparison.png',dpi=160);plt.close(fig)
  text+='<h2>၇။ DanceTrack stress diagnostic — independent test မဟုတ်ပါ</h2><p>MOT result ရပြီးနောက် ထပ်ထည့်သော စစ်ဆေးမှုဖြစ်သည်။ V55/V56 တွင် မြင်ပြီးသား DanceTrack 0001/0002/0006 စုစုပေါင်း 3,108 frames ကိုသာ သုံးထားသည်။ Checkpoint ခြောက်ခုကို ဒီရလဒ်မတွက်မီ hash ဖြင့် lock လုပ်ထားပြီး၊ ဒီ labels ဖြင့် train လုပ်ခြင်း၊ epoch ပြောင်းရွေးခြင်း မလုပ်ပါ။</p><div class="scroll"><table><tr><th>Model</th>'+''.join(f'<th>{m}</th>' for m in metrics)+'</tr>'
  for name,r in zip(names,tm):text+=f'<tr><td>{name}</td>'+''.join(f'<td>{r[m]:,.3f}</td>' for m in metrics)+'</tr>'
  text+='</table></div><img src="transfer_comparison.png" alt="Already observed transfer comparison"><p>မူလ V31 ထက် ပိုကောင်းသော seed အရေအတွက် (စုစုပေါင်း 3): '+html.escape(json.dumps(wins))+'</p>'
  if tm[2]['IDF1']>tm[0]['IDF1'] and tm[2]['HOTA']>tm[0]['HOTA']:
   text+='<div class="box">မြင်ပြီးသား transfer data တွင်လည်း ပျမ်းမျှ IDF1/HOTA တိုးလာသဖြင့် စိတ်ဝင်စားဖွယ် candidate ဖြစ်သည်။ သို့သော် seed variation နှင့် အခြား metrics ကိုပါကြည့်ပြီး၊ မသုံးဖူးသော labeled data ဖြင့် အတည်ပြုမပြီးမချင်း universal improvement ဟု မခေါ်ပါနှင့်။</div>'
  else:
   text+='<div class="box">MOT မှ တိုးတက်မှုကို transfer data တွင် တသမတ်တည်း မရပါ။ Model အသစ်ကို အားလုံးအတွက် solution အဖြစ် မအစားထိုးသေးဘဲ V31 ကို reference အဖြစ် ထိန်းထားပါ။ Training လုပ်ပြီးသားဖြစ်သော်လည်း transfer limitation ရှိနေသည်။</div>'
  text+='<p><a href="transfer_seed_means.csv">Transfer means</a> · <a href="tracking/observed_transfer/combined_metrics.csv">Raw transfer metrics</a> · <a href="observed_transfer_scope.json">Scope / locked model hashes</a> · <a href="transfer_checks.json">Frozen inference checks</a></p>'
 text+='</main></html>';(OUT/'report_my.html').write_text(text);print(json.dumps(dict(means=means,hard_minus_original=delta,hard_minus_control=paired,decision=verdict),indent=2,ensure_ascii=False));print('REPORT COMPLETE')
if __name__=='__main__':main()
