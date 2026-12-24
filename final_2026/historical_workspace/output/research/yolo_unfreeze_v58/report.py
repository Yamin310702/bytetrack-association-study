from pathlib import Path
import json,csv,statistics,os,html
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/matplotlib-v58')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';ARMS=['frozen','det_only','det_identity'];NAMES=['Frozen YOLO','Detection update','Detection + identity update'];METRICS=['IDF1','HOTA','FP','FN','IDSW','Frag'];COLORS=['#29475d','#ca9b57','#178e87']
def read(p):
 with p.open(newline='') as h:return list(csv.DictReader(h))
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def main():
 track=read(OUT/'tracking/validation_development_half/combined_metrics.csv');det=[r for r in read(OUT/'detection_metrics.csv') if r['sequence']=='COMBINED_SEQ'];means=[];dmeans=[];models=[]
 for arm in ARMS:
  rr=[r for r in track if r['variant'].startswith(arm+'_s')];dd=[r for r in det if r['variant'].startswith(arm+'_s')];assert len(rr)==len(dd)==3
  means.append(dict(arm=arm,**{m:statistics.mean(float(r[m]) for r in rr) for m in METRICS}));dmeans.append(dict(arm=arm,**{m:statistics.mean(float(r[m]) for r in dd) for m in ['TP','FP','FN','precision','recall']}))
  for seed in [20261201,20261202,20261203]:models.append(json.loads((OUT/'models'/arm/f's{seed}'/'summary.json').read_text()))
 for seed in [20261201,20261202,20261203]:
  rr=[r for r in models if r['seed']==seed];assert len({r['batch_order_sha256'] for r in rr})==1 and all(r['updates']==198 for r in rr)
 delta={arm:{m:means[ARMS.index(arm)][m]-means[0][m] for m in METRICS} for arm in ARMS[1:]};ddelta={arm:{m:dmeans[ARMS.index(arm)][m]-dmeans[0][m] for m in ['TP','FP','FN','precision','recall']} for arm in ARMS[1:]}
 evidence={}
 for r in models:
  assert r['frozen_detector_parameters_or_buffers_changed']==[];assert r['gradient_max']['identity_head']>0
  g=r['loss_specific_gradient_audit'];assert g['identity']['0']==0
  if r['arm']=='det_identity':assert g['identity']['15']>0
  else:assert g['identity']['15']==0
  evidence[f'{r["arm"]}_s{r["seed"]}']=dict(detector_changed=any(k.startswith('detector.') for k in r['optimizer_changed_keys']),identity_to_P3_gradient=g['identity']['15'],detection_to_P3_gradient=g['detection']['15'],trainable_detector_parameters=r['detector_trainable_parameters'])
 save(OUT/'gradient_verification.json',evidence)
 validation=[dict(arm=arm,**{key:statistics.mean(r['final'][key] for r in models if r['arm']==arm) for key in ['detection_loss','identity_BCE','identity_accuracy']}) for arm in ARMS]
 summary=dict(training_runs=9,epochs=2,updates_each=198,training_image_pairs=99,identity_train_pairs=325,tracking_frames=636,tracking_means=means,detection_means=dmeans,validation_pair_means=validation,tracking_minus_frozen=delta,detection_minus_frozen=ddelta,independent_test=False,identity_head_used_at_inference=False,downstream_tracker='Original ownV31 + fixedOSNet; same K4originalIoUgate',decision='Fixed-budget pilot; assess detection and tracking separately; no claim universal best model or end-to-end V31 training.')
 summary['decision']='At the fixed operating point, det_only has the highest mean IDF1/HOTA among these three arms, with lower tracking FP/IDSW/Frag but higher FN and lower detection recall. Auxiliary identity loss does not beat detection-only means. Score calibration may contribute; no matched-recall or independent confirmation yet.'
 summary['paired_seed_deltas']={arm:{str(seed):{m:float(next(r for r in track if r['variant']==f'{arm}_s{seed}')[m])-float(next(r for r in track if r['variant']==f'frozen_s{seed}')[m]) for m in METRICS} for seed in [20261201,20261202,20261203]} for arm in ARMS[1:]}
 save(OUT/'summary.json',summary)
 for path,rows in [(OUT/'tracking_seed_means.csv',means),(OUT/'detection_seed_means.csv',dmeans)]:
  with path.open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
 for ax,m in zip(axes.flat,METRICS):
  vv=[r[m] for r in means];ax.bar(range(3),vv,color=COLORS);ax.set_xticks(range(3),['Frozen','Det loss','Det + ID'],fontsize=10);ax.set_title(m+(' ↑' if m in ['IDF1','HOTA'] else ' ↓'));ax.set_ylim(0,max(vv)*1.18);ax.spines[['top','right']].set_visible(False)
  for i,v in enumerate(vv):ax.text(i,v+max(vv)*.02,f'{v:.3f}' if m in ['IDF1','HOTA'] else f'{v:,.1f}',ha='center',fontsize=10)
 fig.suptitle('V58 · Partial YOLO unfreeze · Same frozen own V31 tracker\nThree-seed means · Reused MOT development, 636 frames',fontsize=14);fig.savefig(OUT/'tracking_comparison.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
 for ax,m in zip(axes,['recall','precision','FN']):
  vv=[r[m] for r in dmeans];ax.bar(range(3),vv,color=COLORS);ax.set_xticks(range(3),['Frozen','Det loss','Det + ID']);ax.set_title('Detection '+m+(' ↓' if m=='FN' else ' ↑'));ax.set_ylim(0,max(vv)*1.18)
  for i,v in enumerate(vv):ax.text(i,v+max(vv)*.02,f'{v:.2f}',ha='center',fontsize=10)
 fig.suptitle('Detection coverage at score floor 0.1 / IoU 0.5 · Not AP',fontsize=13);fig.savefig(OUT/'detection_comparison.png',dpi=160);plt.close(fig)
 def table(rows,cols):
  x='<table><tr><th>Model</th>'+''.join(f'<th>{m}</th>' for m in cols)+'</tr>'
  for name,r in zip(NAMES,rows):x+=f'<tr><td>{name}</td>'+''.join(f'<td>{r[m]:,.3f}</td>' for m in cols)+'</tr>'
  return x+'</table>'
 positive=all(delta['det_identity'][m]>0 for m in ['IDF1','HOTA'])
 verdict='ဒီ fixed-threshold pilot တွင် detection-only update က ပျမ်းမျှ IDF1/HOTA အမြင့်ဆုံးရသည်။ မူလထက် FP၊ IDSW နှင့် Frag လျော့သော်လည်း FN တိုးပြီး detection recall ကျသည်။ Identity loss ထပ်ပေါင်းခြင်းက detection-only means ကို မကျော်ပါ။ ဒါကြောင့် cleaner detections / precision တိုးခြင်းရှိသော်လည်း missing-person ပြဿနာ မဖြေရှင်းသေးပါ။' if all(delta['det_only'][m]>0 for m in ['IDF1','HOTA']) else ('Joint update တွင် ပျမ်းမျှ IDF1 နှင့် HOTA နှစ်ခုလုံး frozen control ထက် တက်သည်။ သို့သော် fixed-budget development pilot သာဖြစ်ပြီး FN/FP/IDSW/Frag နှင့် seed variation ကိုပါ ကြည့်ရမည်။' if positive else 'YOLO ကို unfreeze လုပ်ထားသော်လည်း frozen control ထက် IDF1/HOTA နှစ်ခုလုံး ပိုကောင်းကြောင်း မပြနိုင်ပါ။ Detection တိုးတက်ခြင်းနှင့် identity continuity တိုးတက်ခြင်းကို သီးခြားကြည့်ရမည်။')
 h='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V58 — YOLO unfreeze test</title><style>body{font-family:"Myanmar Sangam MN","Noto Sans Myanmar",Arial,sans-serif;line-height:1.95;background:#edf3f5;color:#243d4b;margin:0}main{max-width:1080px;margin:auto;padding:32px;background:white}h2{margin-top:35px}.box{padding:20px;background:#e8f4f0;border-left:5px solid #178e87}.warn{background:#fff4e5;border-color:#c89550}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:10px;border-bottom:1px solid #d9e4e9;text-align:left}th{background:#eef4f7}img{width:100%}pre{padding:18px;background:#f2f6f8;line-height:1.8;overflow:auto}a{color:#087d83}</style><main><p>2026-12-12 · V58 · Three-seed controlled pilot</p><h1>YOLO ကို unfreeze လုပ်၍ update လုပ်ရင် ပိုကောင်းသလား?</h1><div class="box"><b>အမှန်တကယ် train လုပ်ပြီး စမ်းထားသည်။</b><p>YOLO နောက်ပိုင်း Neck / Detection layers ကို update လုပ်ထားပြီး၊ gradient နှင့် weights ပြောင်းခြင်းကို စစ်ထားသည်။ Arm သုံးခု × seeds သုံးခု = training runs 9 ခု၊ run တစ်ခုလျှင် epoch 2 / optimizer updates 198 ဖြစ်သည်။</p></div>
<h2>၁။ အဓိကရလဒ်</h2><p>'''+verdict+'''</p><div class="scroll">'''+table(means,METRICS)+'''</div><img src="tracking_comparison.png" alt="Tracking metrics across three matched YOLO conditions">
<p>အထက်ဇယားသည် MOT17-09/13 reused development windows 636 frames မှ sequence-combined metrics ကို seed သုံးခုအလိုက် ပျမ်းမျှယူထားခြင်း ဖြစ်သည်။ IDF1/HOTA မြင့်လေကောင်း၊ counts နည်းလေကောင်းသည်။ ပုံတစ်ပုံစီ သို့ frame chunks ၏ IDF1/HOTA ကို ပျမ်းမျှယူထားခြင်း မဟုတ်ပါ။</p>
<h2>၂။ Control သုံးခုက ဘာကွာသလဲ?</h2><table><tr><th>Arm</th><th>ဘယ် weights update လုပ်သလဲ?</th><th>ရည်ရွယ်ချက်</th></tr><tr><td>Frozen YOLO</td><td>Identity head အသစ်သာ train; YOLO မပြောင်း</td><td>Detector ကို မပြောင်းသော control</td></tr><tr><td>Detection update</td><td>Detection loss က YOLO ကို update; identity head ကိုလည်း train သော်လည်း identity features ကို detach</td><td>Detector fine-tuning တစ်ခုတည်း၏ အကျိုး</td></tr><tr><td>Detection + identity update</td><td>Detection loss + identity loss က shared YOLO P3 features ကို update</td><td>Identity supervision က detector fine-tuning အပြင် အထောက်အကူဖြစ်သလား?</td></tr></table>
<p>Arm များတွင် seed အလိုက် initial YOLO / identity head weights၊ image-pair order၊ data၊ epoch နှင့် learning rates တူသည်။ Trainable YOLO layers သည် 15 / 18 / 21 / 22 ဖြစ်ပြီး backbone နှင့် ကျန် layers ကို freeze ထားသည်။ BatchNorm running statistics နှင့် DFL integral ကို မပြောင်းပါ။ YOLO တစ်ခုလုံး unfreeze လုပ်ထားခြင်း မဟုတ်ပါ။</p>
<h2>၃။ Backpropagation architecture</h2><pre>Two real video frames (training 320 × 320)
                  ↓
YOLO backbone [frozen] → neck [selected layers trainable]
                  ├─ Detection head → L_detection
                  └─ Shared P3 feature map
                        ↓ differentiable bilinear ROI sampling
                   Source / candidate 64D descriptors
                        ↓ abs difference + product (128D)
                   LayerNorm → MLP 64 → ReLU → 16 → ReLU → 1
                        ↓
                   L_identity (weighted BCE)

Joint arm: L_total = L_detection + L_identity
           backward() → AdamW → YOLO neck/head + identity weights update

Inference: Updated YOLO boxes → fixed OSNet → fixed own V31
           → own Hungarian / lifecycle → person IDs</pre>
<div class="box warn"><b>အရေးကြီးသော scope</b><p>Identity head အသစ်သည် training အတွက် auxiliary head ဖြစ်သည်။ Inference မှာ OSNet / V31 အစားထိုးအသုံးမပြုပါ။ V31 association loss ကို YOLO ဆီ တိုက်ရိုက်ပြန်ပို့ထားသော end-to-end tracker မဟုတ်ပါ။ ယခု test သည် <b>YOLO update လုပ်ခြင်းက တူညီသော downstream tracker ကို ဘယ်လိုထိခိုက်သလဲ</b> ဆိုတာကို သီးခြားစစ်ခြင်းဖြစ်သည်။ NMS နှင့် Hungarian ကို gradient graph ထဲ မထည့်ထားပါ။</p></div>
<h2>၄။ ဘယ် data နဲ့ train လုပ်သလဲ?</h2><p>အရင် actual candidate-query study မှ real image pairs ကို ပြန်သုံးသည်။ Train သည် MOT17-04/05/11 ပထမပိုင်းများမှ image pairs 99 ခု၊ identity pairs 325 ခု (same-person 95 / different-person 230) ဖြစ်သည်။ Validation image pairs 26 ခု၊ identity pairs 36 ခု ဖြစ်သည်။ Current GT box ကို ROI forward input မပေးပါ။ ROI အတွက် observed detector boxes ကို သုံးပြီး GT ကို detection targets / identity labels အဖြစ်သာ သုံးသည်။ Data နဲ့ label hashes စစ်ထားသည်။</p>
<p>Training input 320၊ tracking inference 640 ဖြစ်သည်။ YOLO learning rate 0.00001၊ identity head 0.001၊ AdamW weight decay 0.0001၊ gradient clip 10 ဖြစ်သည်။ Final epoch 2 ကို အရင်သတ်မှတ်ထားပြီး metrics ကြည့်ကာ seed / epoch / threshold ပြန်ရွေးထားခြင်း မရှိပါ။ ဒီ pilot က best epoch ကို ရှာထားသော model မဟုတ်ပါ။</p>
<h2>၅။ Detection ကို သီးခြားကြည့်မယ်</h2><div class="scroll">'''+table(dmeans,['TP','FP','FN','precision','recall'])+'''</div><img src="detection_comparison.png" alt="Detection coverage after YOLO update"><p>Score floor 0.1၊ NMS IoU 0.7၊ GT matching IoU 0.5 ဖြစ်သည်။ TrackEval preprocessing ဖြင့် valid / ignored GT ကို ကိုင်တွယ်ပြီး frame တစ်ခုစီတွင် maximum-cardinality one-to-one detection matching ကို သုံးထားသည်။ ဒီကိန်းများသည် detection coverage ဖြစ်ပြီး AP/mAP မဟုတ်ပါ။ Tracking FN နှင့် detection FN တို့လည်း တူညီသောအရာ မဟုတ်ပါ။</p>
<h2>၆။ Gradient အမှန်တကယ် ရောက်သလား?</h2><p>Frozen arm တွင် YOLO weights မပြောင်းကြောင်း၊ update arms တွင် weights ပြောင်းကြောင်း၊ backbone / BN running stats / frozen parameters မပြောင်းကြောင်း စစ်ထားသည်။ Joint arm ၏ identity loss သည် shared P3 layer 15 ဆီ gradient ရောက်သည်။ Detection-only arm တွင် detach လုပ်ထားသဖြင့် identity gradient က YOLO ဆီ မရောက်ပါ။ Final head ကို zero-init လုပ်ထားသောကြောင့် စတင်ချိန်၌ shared identity gradient သုညဖြစ်နိုင်ပြီး၊ audit ကို training ပြီးမှ စစ်ထားသည်။</p>
<h2>၇။ ကန့်သတ်ချက်နှင့် ဘယ်လိုဆုံးဖြတ်ရမလဲ?</h2><ul><li>Small-data / two-epoch pilot ဖြစ်ပြီး YOLO အားလုံးကို update လုပ်ထားခြင်း မဟုတ်ပါ။ ပိုကောင်းသော unfreeze configuration အားလုံးကို စမ်းပြီးဟု မဆိုလိုပါ။</li><li>MOT labels သည် pedestrian-only ဖြစ်၍ COCO အခြား classes အတွက် ပြည့်စုံသော labels မရှိပါ။ Training detection loss တွင် ignore-region mask အပို မသုံးထားပါ။</li><li>YOLO ပြောင်းလျှင် detection score၊ boxes နှင့် crops distribution ပြောင်းသည်။ မူလ detector နှင့် train ထားသော frozen V31 အတွက် distribution shift ဖြစ်နိုင်သည်။ ယခုရလဒ်မှ error အားလုံး ဒီအချက်ကြောင့်ဟု မသက်သေပြပါ။</li><li>Identity validation pairs 36 ခုသာရှိသည်။ Identity loss ကျခြင်းတစ်ခုတည်းဖြင့် whole-video tracking ပိုကောင်းကြောင်း မကောက်ပါနှင့်။</li><li>ဒီ scenes များကို ယခင်က စမ်းဖူးပြီးသားဖြစ်၍ independent test မဟုတ်ပါ။ Seed သုံးခုသည် statistical significance သက်သေ မဟုတ်ပါ။</li></ul>
<h2>၈။ Evidence နှင့် checkpoints</h2><ul><li><a href="summary.json">Summary / deltas</a> · <a href="tracking_seed_means.csv">Tracking means</a> · <a href="detection_seed_means.csv">Detection means</a></li><li><a href="gradient_verification.json">Gradient verification</a> · <a href="split_checks.json">Train split checks</a> · <a href="plan.json">Locked plan</a></li><li><a href="tracking/validation_development_half/combined_metrics.csv">Raw seed tracking metrics</a> · <a href="detection_metrics.csv">Raw detection metrics</a></li>'''
 for arm in ARMS:
  for seed in [20261201,20261202,20261203]:h+=f'<li><a href="models/{arm}/s{seed}/final.pt">{arm} · seed {seed} checkpoint</a> · <a href="models/{arm}/s{seed}/summary.json">training audit</a></li>'
 h+='</ul><h2>၉။ Image-pair validation losses</h2><div class="scroll">'+table(validation,['detection_loss','identity_BCE','identity_accuracy'])+'</div><p>Fixed epoch 2 တွင် တိုင်းတာထားခြင်းဖြစ်ပြီး၊ losses ကြည့်ပြီး epoch ပြောင်းမရွေးထားပါ။ Weighted BCE၊ raw detection loss နှင့် tracking IDF1/HOTA တို့သည် အဓိပ္ပာယ်မတူသော metrics ဖြစ်သည်။ Identity validation pairs 36 ခုသာရှိသဖြင့် ဒီ loss တစ်ခုတည်းအပေါ် အကြောင်းရင်းအားလုံး မကောက်ပါနှင့်။</p><div class="box warn"><b>Score calibration ကန့်သတ်ချက်</b><p>Threshold တန်ဖိုးတူသည်ဆိုသော်လည်း YOLO update ပြီး confidence score distribution ပြောင်းနိုင်သည်။ FP လျော့၍ recall ကျလာခြင်းအချို့သည် ပိုသတိထားသော operating point ဖြစ်လာခြင်းကြောင့် ဖြစ်နိုင်သည်။ ဒီရလဒ်တစ်ခုတည်းဖြင့် localization သို့မဟုတ် identity features ပိုကောင်းလာခြင်းကို သီးခြား မသက်သေပြပါ။ နောက်ထပ် အတည်ပြုလိုလျှင် development data တွင် matched-recall / matched-FP threshold control သတ်မှတ်ပြီး မသုံးဖူးသော data တွင် fixed setting ဖြင့် စမ်းရမည်။ ယခု pilot တွင် ထို control မလုပ်ရသေးပါ။</p></div><p>YOLO architecture / detection loss သည် Ultralytics implementation ဖြစ်ပြီး OSNet သည် pretrained author model ဖြစ်သည်။ ကိုယ်ပိုင် implementation အပိုင်းသည် differentiable ROI integration၊ auxiliary identity MLP၊ loss/gradient wiring၊ controlled training နှင့် downstream KF/Hungarian/V31 tracker ဖြစ်သည်။</p><p><a href="training_checks.json">Training checks</a> · <a href="runtime.json">Local runtime / imported-source hashes</a> · <a href="inference_checks.json">Inference checks</a></p></main></html>';(OUT/'report_my.html').write_text(h);print(json.dumps(summary,indent=2,ensure_ascii=False));print('REPORT COMPLETE')
if __name__=='__main__':main()
