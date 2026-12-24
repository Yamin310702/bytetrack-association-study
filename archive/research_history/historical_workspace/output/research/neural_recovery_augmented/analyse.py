"""Report negative or positive outcomes without selecting a seed."""
import csv,html,importlib.util,inspect,json,os,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';sys.path.insert(0,str(ROOT/'neural_recovery_reid'));import reid_runtime as e
c=e.c
s=importlib.util.spec_from_file_location('aug_analysis_base',ROOT/'neural_recovery_study/analyse.py');old=importlib.util.module_from_spec(s);sys.modules[s.name]=old;s.loader.exec_module(old)
METHODS=['none','reid_archive','repeat_control','augmented'];LABELS=['No recovery','Original ReID MLP','Repeated clean control','Synthetic-augmented MLP']
def read(name):return list(csv.DictReader((OUT/name).open()))
def write(name,rows):
 if rows:c.c.write(OUT/name,rows)
 else:(OUT/name).write_text('')
def pick(rows,**kw):return next(q for q in rows if all(q[k]==v for k,v in kw.items()))
def report(recovery,ci,stagecounts):
 tracking=[];pairs=[];effects=[]
 for seed in [20261124,20261125,20261126]:
  root=OUT if seed==20261124 else OUT/('seed'+str(seed));metrics=list(csv.DictReader((root/'combined_metrics.csv').open()));pred=list(csv.DictReader((root/'outer_pair_predictions.csv').open()))
  for method in METHODS:
   q=pick(metrics,variant=method);tracking.append(dict(seed=seed,model=method,**{k:float(q[k]) for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']}))
   if method=='none':continue
   rr=[q for q in pred if q['model']==method];scores=np.array([float(q['score']) for q in rr]);y=np.array([int(q['label']) for q in rr]);cut=np.array([float(q['threshold']) for q in rr]);yes=scores>=cut;tp=int(np.sum(yes&(y==1)));fp=int(np.sum(yes&(y==0)));fn=int(np.sum(~yes&(y==1)));tn=int(np.sum(~yes&(y==0)));pairs.append(dict(seed=seed,model=method,N=len(y),TP=tp,FP=fp,FN=fn,TN=tn,precision_pct=100*tp/max(1,tp+fp),recall_pct=100*tp/max(1,tp+fn),accuracy_pct=100*(tp+tn)/len(y)))
  for ref in ['reid_archive','repeat_control','none']:
   a=pick(metrics,variant='augmented');b=pick(metrics,variant=ref);effects.append(dict(seed=seed,reference=ref,**{k:float(a[k])-float(b[k]) for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']}))
 write('three_seed_tracking_metrics.csv',tracking);write('three_seed_pair_metrics.csv',pairs);write('three_seed_augmentation_effect.csv',effects)
 # Diagnostic only, no extra parameter tuning using these summaries.
 with np.load(OUT/'training_pairs.npz') as f:base,y,policies=f['base'],f['labels'],f['policies']
 distribution=[]
 for group,mask in [('clean',policies=='clean'),('synthetic',policies!='clean')]:
  for label in [0,1]:
   q=base[mask&(y==label)];distribution.append(dict(group=group,label=label,N=len(q),mean_detection_confidence=float(q[:,5].mean()),mean_ReID_similarity=float(q[:,-2].mean()),mean_gap_over_fps=float(q[:,6].mean()),mean_IoU=float(q[:,0].mean())))
 write('feature_distribution.csv',distribution)
 audit=read('pair_label_audit.csv');negative_breakdown=[]
 for policy in dict.fromkeys(q['policy'] for q in audit):
  rr=[q for q in audit if q['policy']==policy and q['label']=='0'];negative_breakdown.append(dict(policy=policy,negative=len(rr),different_supported_GT=sum(bool(q['target_GT']) for q in rr),no_valid_GT_support=sum(q['label_reason']=='negative_no_valid_GT_support' for q in rr),ReID_similarity_ge_080=sum(float(q['similarity'])>=.8 for q in rr)))
 write('negative_example_diagnostic.csv',negative_breakdown)
 lines=['TRAINING-ONLY AUGMENTED RECOVERY: ACTUAL THREE-SEED EXPERIMENT','',
 'RESULT: This prescribed synthetic augmentation did NOT improve the original ReID MLP. IDF1 and HOTA are lower than the archived original model in all three seeds. More training examples are not automatically better. Preserve the original baseline and record this as a negative pilot, not a successful improvement.',
 '', 'WHAT WAS TRAINED',
 'Same frozen MOT YOLOX cache, frozen OSNet x0.25, original OpenCV Kalman/lifecycle/high stage, recovery IoU>=.50,52->32->16->1 MLP with2241 parameters. No new detector or ReID fine tuning.',
 'Synthetic teacher rollouts: light drop5%/demote20% and moderate drop10%/demote35%, two fixed random seeds each, per-box independent of GT. Drop removes a detector observation; demotion changes retained high-score detections>=.60 to score.20, keeping their geometry and frozen image feature. Original low-score scores unchanged. Degradation occurs after cached detection/NMS, not a retrained detector.',
 'No-recovery teacher trackers see only perturbed current/past detections, never GT. Offline CLEAR ownership and unique current GT support supply conservative labels afterward. Same source-ownership consistency and ambiguous/ignored GT exclusions as original. Every original clean teacher export and all517 clean features/labels reproduce exactly.',
 'Total pool7106 labeled pair observations:517 original clean +6589 synthetic.6003 positive/1103 negative. The synthetic rows reuse the same videos and can be correlated/near duplicate; they are NOT6589 new people or independent real occlusions.',
 'For each outer scene fold ONLY the four inner training scenes contribute augmented rows. Original clean two-scene validation and held-out one-scene test unchanged. All seven scenes were previously inspected; retrospective cross-scene development, not independent validation. Augmentation from a held-out scene is excluded from gradients, scaler, early stopping and threshold selection in that fold.',
 'Three fixed model seed bases20261124/25/26; actual fold seed base+100*i. Four variants: no recovery; original frozen ReID MLP checkpoint; equal-size repeated-original training control; new augmented training.42 new models:7 folds x2 training strategies x3 seeds. All seeds reported.',
 'Repeated control includes every original training pair once plus replacement samples to equal augmented train count. Same max200 epochs/batch64/AdamW lr.001 wd.001, train-only class weight/scaler, validation BCE early stop patience30, cutoff selected by validation F0.5 among.50/.60/.70/.80/.90/.95. Actual gradient steps may differ due early stopping; this control is not an exact fixed-gradient-budget experiment.',
 '', 'ALL-SEED FULL TRACKING /2652 CLEAN FRAMES',
 'seed | model | FP | FN | IDSW | Frag | IDF1 | HOTA']
 for q in tracking:lines.append(str(q['seed'])+' | '+q['model']+' | '+' | '.join(f'{q[k]:.4f}' if k in ['IDF1','HOTA'] else str(int(q[k])) for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']))
 lines+=['','AUGMENTED MINUS ORIGINAL: IDF1/HOTA regress in all seeds; FN improves in seed24 only.', 'seed | dFP | dFN | dIDSW | dFrag | dIDF1 | dHOTA']
 for q in effects:
  if q['reference']=='reid_archive':lines.append(str(q['seed'])+' | '+' | '.join(f'{q[k]:+.4f}' if k in ['IDF1','HOTA'] else f'{q[k]:+.0f}' for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']))
 lines+=['','CLEAN HELD-OUT PAIR CLASSIFICATION / original517 labels per method', 'seed | model | TP | FP | FN | TN | accepted precision | same-person recall']
 for q in pairs:lines.append(f'{q["seed"]} | {q["model"]} | {q["TP"]} | {q["FP"]} | {q["FN"]} | {q["TN"]} | {q["precision_pct"]:.2f}% | {q["recall_pct"]:.2f}%')
 lines+=['Precision/recall here are conservative benchmark-pair metrics, not calibrated identity recognition. Pair labels collected on no-recovery rollouts; closed-loop tracking has a distribution difference.',
 '', 'PRIMARY-SEED FIXED LOW-VISIBILITY COHORT /233', 'method | same ID | different ID | no post match | no anchor']
 for m in METHODS:
  q=pick(recovery,variant=m,gap_band='ALL');lines.append(m+' | '+' | '.join(str(q.get(k,0)) for k in ['same_ID','different_ID','no_post_match','no_anchor']))
 lines+=['Baseline-anchored same233 events; first post-gap CLEAR match in up to5 consecutive valid visible frames; wrong first ID stays wrong. Low visibility<.3 is not necessarily full occlusion.',
 '', 'DIAGNOSIS: MEASURED FACTS VERSUS POSSIBLE CAUSES',
 'Measured: original clean positives325/517=62.86%; synthetic positives5678/6589=86.17%. Augmentation substantially changes class distribution. Many new positives come from boxes originally high-confidence and demoted artificially, not naturally difficult low-score detections. Features and gradients therefore see a different population. Exact class and feature summaries in feature_distribution.csv and negative_example_diagnostic.csv.',
 'Measured positive feature shift: clean vs synthetic mean ReID similarity .729 vs .849, IoU .715 vs .832, gap/fps .260 vs .117. Synthetic positive pairs are on average closer in appearance/geometry and shorter-gap. These are corpus diagnostics, not independent causal tests.',
 'Plausible explanations: synthetic detector failures may not resemble real occlusion, clean-looking demoted boxes can be easier than natural low-score boxes, overlapping augmented trajectories are correlated, and no-recovery teacher rollouts differ from learned closed loop. These causes are hypotheses; this experiment does not isolate each causal contribution. A larger count alone does not establish more useful diversity.',
 'The equal-size repeated control is competitive and often better. Therefore added data volume/update opportunity alone does not justify accepting the synthetic model. Do not infer that more carefully collected REAL training pairs or all neural training would fail.',
 '', 'PRIMARY EXPLORATORY PAIRED-SCENE BOOTSTRAP /5000',
 'Whole-scene resampling of fixed OOF predictions; Identity count and HOTA alpha-stat recombination, no chunk-score averaging. Shared train folds, no retraining and no selection-bias correction. Descriptive uncertainty only.',
 'new minus reference | metric | observed delta | percentile95% interval']
 for q in ci:
  if q['metric'] in ['IDF1','HOTA','same_ID_pp']:lines.append(f'{q["variant"]} - {q["reference"]} | {q["metric"]} | {q["observed_delta"]:+.4f} | [{q["CI_low"]:+.4f},{q["CI_high"]:+.4f}]')
 lines+=['','မြန်မာလို လွယ်လွယ်ရှင်းပြချက်',
 'MLP ကို training data ပိုပေးပြီး တကယ်ပြန် train လုပ်ထားပါတယ်။ သို့သော် ဒီနည်းနဲ့ ရလဒ် မတိုးတက်ပါ။ မူလ ReID MLP ကို အစားမထိုးသင့်ပါ။',
 'မူလ pair၅၁၇ခုအပြင် confidenceအတုလျှော့ခြင်း၊ detectionအတုဖယ်ခြင်းကနေ synthetic pairs၆၅၈၉ခု ထပ်ရပါတယ်။ ဒါက လူသစ်တွေ၊ videoသစ်တွေ သို့မဟုတ် real occlusionသစ်တွေ မဟုတ်ပါ။',
 'Train sceneလေးခုမှာသာ synthetic data သုံးပါတယ်။ Validationနှစ်ခုနဲ့ testတစ်ခုကို မပြောင်းပါ။ မူလdataကို ထပ်ပွားtrainလုပ်သော control ကိုပါ စမ်းထားပါတယ်။',
 'Seedသုံးခုလုံးမှာ augmented model၏ IDF1/HOTAက မူလ ReID MLPထက်ကျပါတယ်။ FNက ပထမseedမှာသာလျော့ပြီး ကျန်နှစ်ခုမှာတိုးပါတယ်။ ဒါကြောင့် dataများလို့ အလိုအလျောက်ပိုကောင်းမယ်လို့မဆိုနိုင်ပါ။',
 'ဖြစ်နိုင်တဲ့အကြောင်းရင်းက high-confidence boxကောင်းတွေကို scoreအတုလျှော့ပြီး low-scoreလိုသင်ပေးတာဟာ တကယ်ကွယ်နေတဲ့ boxခက်တွေနဲ့ မတူနိုင်ခြင်းပါ။ Synthetic dataမှာ positive ratioလည်း အများကြီးမြင့်သွားပါတယ်။ ဒီအချက်တွေကို တွေ့ထားပေမယ့် တစ်ခုတည်းက အကြောင်းရင်းအတိအကျဟု မသက်သေပြသေးပါ။',
 'နောက်အဆင့်အဖြစ် မူလ modelကိုထိန်းပြီး training scenesထဲက သဘာဝအတိုင်း ဖြစ်သော recovery failure/hard negative pairsကို တိုးစုသင့်ပါတယ်။ လက်ရှိ strong MOT detector၏ first-half outputsကို localမှာ မရှိသေးသဖြင့် ဒီစမ်းသပ်မှုက first-half real detection training မဟုတ်ပါ။ Modelတစ်မျိုးပြောင်းပြီး dataတိုးလျှင် detector domainကွာခြားမှုပါ ရောသွားနိုင်ပါတယ်။',
 '', '교수님께 설명하기',
 '“학습 데이터가 부족한지 확인하려고 학습 장면에서만 검출 누락과 confidence 저하를 만들어 pair를 늘렸습니다. 517개에서 7,106개가 되었지만, 추가된 6,589개는 실제 새 영상이 아니라 synthetic pair입니다. 같은 수만큼 기존 pair를 반복한 control도 비교했습니다. 세 seed에서 IDF1과 HOTA가 원래 모델보다 낮아졌습니다. 따라서 이 augmentation은 채택하지 않고, 실제 recovery 실패와 hard negative를 더 수집하는 방향으로 진행하려고 합니다.”']
 (OUT/'report.txt').write_text('\n'.join(lines)+'\n');plot(tracking,pairs);html_report(tracking,pairs,recovery,distribution)
def plot(tracking,pairs):
 os.environ['MPLCONFIGDIR']='/private/tmp/bytetrack_audit_mpl';import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 colors=['#167f78','#8c72b2','#c7626c'];fig,axes=plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
 for ax,key in zip(axes,['IDSW','IDF1','HOTA']):
  for method,label,color in zip(METHODS[1:],LABELS[1:],colors):
   rr=[q for q in tracking if q['model']==method];ax.plot(range(3),[q[key] for q in rr],'o-',label=label,color=color)
  ax.axhline(pick(tracking,seed=20261124,model='none')[key],color='#65758b',ls='--',label='No recovery');ax.set_xticks(range(3),['Seed24','Seed25','Seed26']);ax.set_title(key+(' (lower better)' if key=='IDSW' else ' (higher better)'));ax.grid(alpha=.15)
 handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=4,fontsize=9)
 fig.suptitle('Training-only synthetic augmentation did not improve the original model',fontsize=16,weight='bold');fig.savefig(OUT/'three_seed_comparison.png',dpi=180);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained');xx=np.arange(3)
 for ax,key in zip(axes,['precision_pct','recall_pct']):
  for j,(method,label,color) in enumerate(zip(METHODS[1:],LABELS[1:],colors)):
   vals=[pick(pairs,seed=seed,model=method)[key] for seed in [20261124,20261125,20261126]];ax.bar(xx+.25*(j-1),vals,width=.24,label=label,color=color)
  ax.set_xticks(xx,['Seed24','Seed25','Seed26']);ax.set_ylim(0,105);ax.set_title('Accepted-pair precision' if key=='precision_pct' else 'Same-person pair recall');ax.legend(fontsize=8)
 fig.suptitle('Clean held-out pair classification; original 517 labels',fontsize=15);fig.savefig(OUT/'pair_comparison.png',dpi=180);plt.close(fig)
def table(rows,keys):return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(q[k]))+'</td>' for k in keys)+'</tr>' for q in rows)+'</table></div>'
def html_report(tracking,pairs,recovery,distribution):
 rr=[]
 for seed in [20261124,20261125,20261126]:
  for method in METHODS[1:]:
   q=pick(tracking,seed=seed,model=method);rr.append(dict(Seed=seed,Model=LABELS[METHODS.index(method)],**{k:f'{q[k]:.3f}' if k in ['IDF1','HOTA'] else str(int(q[k])) for k in ['FN','IDSW','Frag','IDF1','HOTA']}))
 text='''<!doctype html><html lang="my"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Training augmentation experiment</title><style>body{font-family:Arial,"Myanmar Sangam MN",sans-serif;background:#eef3f7;color:#193046;line-height:1.9;margin:0}main{max-width:1100px;margin:30px auto;background:white;border-radius:18px;padding:32px}h1{line-height:1.5}h2{color:#147f78;margin-top:35px}.result{padding:20px;background:#fff0ef;border-left:5px solid #c7626c}.note{background:#f3f6f9;padding:18px}img{width:100%}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px;border-bottom:1px solid #dbe4ed;text-align:left}th{background:#edf4f7}a{color:#087e83}pre{white-space:pre-wrap;font-size:13px;background:#f5f7fa;padding:18px}</style><main><small>25 November 2026 · Training-only augmentation · Three seeds · Retrospective MOT17 pilot</small><h1>Training data တိုးပေးရင်<br>MLP ပိုကောင်းလာသလား?</h1><p class="result"><b>ဒီ augmentation နည်းနဲ့တော့ မကောင်းလာပါ။</b> Seed ၃ မျိုးလုံးမှာ မူလ ReID MLP ထက် IDF1/HOTA ကျသွားပါတယ်။ ဒါကြောင့် မူလ model ကို ထိန်းထားပြီး ဒီ augmented model ကို အစားမထိုးပါ။</p><h2>၁။ ဘာပြောင်းထားသလဲ?</h2><p>မူလ clean pairs <b>517</b> ခုအပြင် synthetic pairs <b>6,589</b> ခု ထပ်ထုတ်ပြီး စုစုပေါင်း <b>7,106</b> ခု ရပါတယ်။ Training scenes မှာ detectionတချို့ကို ဖယ်ခြင်းနဲ့ high-confidence boxesတချို့ကို score0.20အထိ လျှော့ခြင်းကို အတုဖန်တီးထားပါတယ်။</p><p class="note">ဒီ data က real videoအသစ် သို့မဟုတ် လူအသစ် မဟုတ်ပါ။ ရှိပြီးသား video/detections ကို ပုံစံပြောင်းပြီး ပြန်သုံးထားတဲ့ correlated examples ဖြစ်ပါတယ်။</p><p>Detector၊ frozen OSNet၊ Kalman Filter၊ IoU gate0.50၊ MLP architectureနဲ့ actual tracking testကို မပြောင်းပါ။ Foldတစ်ခုမှာ train scenesလေးခုက dataသာ trainလုပ်ဖို့ သုံးပြီး validationနှစ်ခုနဲ့ testတစ်ခုမှာ clean dataအတိုင်း ထားပါတယ်။</p><h2>၂။ ဘယ် control နဲ့ နှိုင်းသလဲ?</h2><p><b>Original ReID MLP:</b> မူလ trainပြီးသား checkpoint။<br><b>Repeated clean control:</b> မူလ train pairsကို ထပ်ပွားပြီး augmented training countနဲ့တူအောင်ထားခြင်း။<br><b>Synthetic-augmented MLP:</b> မူလနှင့် synthetic training pairs ပေါင်းသုံးခြင်း။</p><h2>၃။ Seedသုံးမျိုးလုံး၏ ရလဒ်</h2>'''+table(rr,['Seed','Model','FN','IDSW','Frag','IDF1','HOTA'])+'''<img src="three_seed_comparison.png" alt="All three training seeds"><p>IDF1/HOTA မြင့်လေကောင်းလေ၊ FN/IDSW/Fragနည်းလေကောင်းလေပါ။ Seed24မှာ FN131လျော့သော်လည်း IDSW35တိုးပြီး IDF1ကျပါတယ်။ Seed25/26မှာ FNပါတိုးပါတယ်။ တစ်ခုတည်းကောင်းသော metricကိုသာ ရွေးပြ၍မရပါ။</p><h2>၄။ ဘာကြောင့် မတိုးတက်တာလဲ?</h2><p><b>သေချာသိသည့်အချက်:</b> Clean dataမှာ လူတူ positive ratio62.86%ဖြစ်ပြီး synthetic dataမှာ86.17%ဖြစ်သွားပါတယ်။ Training distributionက ပြောင်းသွားပါတယ်။ ထပ်ပွား trainသည့် controlကလည်း အများအားဖြင့် augmentationထက်ကောင်းနေပါတယ်။</p><p><b>ဖြစ်နိုင်သည့်အကြောင်း:</b> Boxကောင်းတစ်ခုကို scoreအတုလျှော့ပေးတာဟာ တကယ်ကွယ်နေတဲ့ low-score boxနဲ့ မတူနိုင်ပါ။ အတုလုပ်ထားသော examplesတွေက မူလရုပ်ပုံတွေကို ထပ်သုံးထားတာဖြစ်လို့ diversityနည်းနိုင်ပါတယ်။ ဒါတွေက plausible explanationsဖြစ်ပြီး အကြောင်းရင်းတစ်ခုချင်းကို သီးခြားသက်သေမပြထားသေးပါ။</p><h2>၅။ လူတူ/မတူ pair test</h2><img src="pair_comparison.png" alt="Clean held-out pair classification"><p>Precisionနဲ့ recallကို နှစ်ခုလုံးကြည့်ရပါတယ်။ ဒါတွေက benchmark pair labelsကို ခွဲသည့်ရလဒ်ဖြစ်ပြီး လူတစ်ဦးရဲ့ real identityကို အတည်ပြုခြင်း မဟုတ်ပါ။</p><h2>၆။ Professorကို ဘယ်လိုပြောမလဲ?</h2><p>“학습 장면에서만 검출 누락과 confidence 저하를 만들어 pair를 늘렸습니다. 517개에서 7,106개가 되었지만, 추가된 pair는 실제 새 영상이 아니라 synthetic data입니다. 같은 수만큼 기존 pair를 반복한 control도 비교했습니다. 세 seed에서 IDF1과 HOTA가 원래 모델보다 낮아졌습니다. 따라서 이 augmentation은 채택하지 않고, 실제 recovery 실패와 hard negative를 더 수집하려고 합니다.”</p><h2>၇။ နောက်တစ်ဆင့်</h2><p>မူလ ReID MLPကို သိမ်းထားပါ။ Training-only real recovery failuresနဲ့ similar-person hard negativesကို စုစည်းပြီး label qualityကို စစ်ပါ။ လက်ရှိ strong MOT detector၏ first-half outputsက localမှာ မရှိသေးပါ။ အဲဒီ same-detector outputsကို ရရှိမှ first-half real examplesနဲ့ ဒုတိယနှိုင်းယှဉ်မှုကို ရှင်းလင်းစွာ လုပ်နိုင်ပါမယ်။ Synthetic augmentationမအောင်မြင်ခြင်းသည် real dataတိုးစုခြင်း သို့မဟုတ် neural approachအားလုံး မအောင်မြင်ဟု မဆိုလိုပါ။</p><p class="note">Checkpoint42ခု၊ archived tracker exports42ခု၊ archived pair scores1,551ခု၊ clean517 labels/features၊ train-only scalerနဲ့ scene separationကို စစ်ပြီးပါပြီ။ Bootstrapသည် whole-scene resamplingဖြစ်ပြီး chunk metricကို ပျမ်းမျှမယူပါ။ ဒီ sceneများကို ယခင်ကစစ်ထားပြီးဖြစ်လို့ independent unseen validationမဟုတ်ပါ။</p><h2>Full evidence</h2><p><a href="report.txt">Full measured report</a> · <a href="three_seed_tracking_metrics.csv">Tracking CSV</a> · <a href="three_seed_pair_metrics.csv">Pair CSV</a> · <a href="relink_summary.csv">Recovery counts</a> · <a href="bootstrap_CI.csv">Bootstrap</a> · <a href="feature_distribution.csv">Feature distribution</a> · <a href="verification_checks.json">Verification</a></p></main></html>'''
 (OUT/'report_my.html').write_text(text)
def main():
 source=inspect.getsource(old.main);before="[('mlp','none'),('gru','none'),('mlp','iou_cardinal'),('gru','iou_cardinal'),('mlp','iou_tuned'),('gru','iou_tuned'),('gru','mlp')]";after="[('augmented','reid_archive'),('augmented','repeat_control'),('augmented','none'),('repeat_control','reid_archive')]";assert source.count(before)==1;source=source.replace(before,after).replace("for method in ['mlp','gru']:","for method in METHODS[1:]:").replace('all_48_metric_rows_reverified','all_32_metric_rows_reverified');ns=dict(old.__dict__);ns.update(HERE=HERE,OUT=OUT,METHODS=METHODS,read=read,write=write,report=report);(HERE/'analysis_adapter.py').write_text(source);exec(compile(source,str(HERE/'analysis_adapter.py'),'exec'),ns);ns['main']()
if __name__=='__main__':main()
