"""Full tracking, fixed-cohort re-link, paired scene bootstrap and all seeds."""
import csv,importlib.util,inspect,json,os,sys
from pathlib import Path
import numpy as np
import reid_runtime as e
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';c=e.c
spec=importlib.util.spec_from_file_location('reid_analysis_base',ROOT/'neural_recovery_study/analyse.py');old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
METHODS=['none','geometry_matched','hsv_central_archive','hsv_full','reid_tuned','mlp_reid']
LABELS=['No recovery','Geometry MLP','Central HSV MLP','Full HSV MLP','IoU + ReID','ReID MLP']
def read(name):return list(csv.DictReader((OUT/name).open()))
def write(name,rows):
 if rows:c.c.write(OUT/name,rows)
 else:(OUT/name).write_text('')
def pick(rows,**kw):return next(q for q in rows if all(q[k]==v for k,v in kw.items()))
def report(recovery,ci,stagecounts):
 pairseed=[];tracking=[];deltas=[]
 for seed in [20261124,20261125,20261126]:
  root=OUT if seed==20261124 else OUT/('seed'+str(seed));pairs=list(csv.DictReader((root/'outer_pair_predictions.csv').open()));metrics=list(csv.DictReader((root/'combined_metrics.csv').open()))
  for method in METHODS:
   q=pick(metrics,variant=method);tracking.append(dict(seed=seed,model=method,**{k:float(q[k]) for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']}))
   if method=='none':continue
   rr=[q for q in pairs if q['model']==method];scores=np.array([float(q['score']) for q in rr]);labels=np.array([int(q['label']) for q in rr]);cut=np.array([float(q['threshold']) for q in rr]);yes=scores>=cut;tp=int(np.sum(yes&(labels==1)));fp=int(np.sum(yes&(labels==0)));fn=int(np.sum(~yes&(labels==1)));tn=int(np.sum(~yes&(labels==0)));stats=old.pair_stats(scores,labels,0.5)
   fixed=old.pair_stats(scores,labels,0.5)
   pairseed.append(dict(fixed_score_050_precision_pct=100*fixed['precision'],fixed_score_050_recall_pct=100*fixed['recall'],seed=seed,model=method,N=len(rr),TP=tp,FP=fp,FN=fn,TN=tn,precision_pct=100*tp/max(1,tp+fp),recall_pct=100*tp/max(1,tp+fn),accuracy_pct=100*(tp+tn)/len(rr),AUROC=stats['AUROC']))
  for ref in ['geometry_matched','hsv_full','none']:
   r=pick(metrics,variant=ref);new=pick(metrics,variant='mlp_reid');deltas.append(dict(seed=seed,reference=ref,**{k:float(new[k])-float(r[k]) for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']}))
 write('three_seed_pair_metrics.csv',pairseed);write('three_seed_tracking_metrics.csv',tracking);write('three_seed_ReID_effect.csv',deltas)
 lines=['FROZEN PERSON-ReID + OWN MLP RECOVERY / FIXED IoU .50','',
 'Observed result: ReID MLP has higher IDF1/HOTA than matched geometry and same-full-crop HSV in all three prescribed seeds, but differences versus full HSV are small. Only the primary seed beats no-recovery IDF1/HOTA; the other two do not. IDSW does not consistently improve. This is incremental pilot evidence, not stable superiority over the baseline.',
 'Actual experiment: 42 new trained MLP checkpoints, three fixed paired training seeds, six tracking variants, seven outer scene folds each. Read all seeds; no best-seed selection.',
 '', 'MODEL AND PROTOCOL',
 'YOLOX cached detections -> unchanged OpenCV Kalman tracker -> eligible lost track/low-score box pairs with predicted IoU >= .50 -> own MLP score -> cost-limited LAP with unmatched option.',
 'ReID encoder: official OSNet x0.25 from pinned deep-person-reid revision f8cd150fdf77e8d9e1ed143b7f308c2c609ded50. Authors MSMT17 combineall person-ReID checkpoint,4101 training identities,512D output, fully frozen eval. MSMT17 is distinct from MOT17. This research trains only the small association MLP; it does not claim authorship/training of OSNet.',
 'Detector full box clipped to image, floor/ceil,minimum4x8 pixels -> RGB bilinear128x256 -> ImageNet normalization -> OSNet -> L2 normalize. No GT crops or future images. Pretrained data provenance is documented, not an independent audit of all possible source overlap.',
 'Track template initialized at birth; high-score observation only updates t=normalize(.9*t+.1*z). Low-score recovery never overwrites appearance. Cosine similarity c=t^T*z plus validity flag are extra MLP inputs. IoU .50 remains the candidate gate, not a calibrated same-person decision threshold.',
 'Original15 pair geometry features + cosine/validity17 + observed five-step6D history30 + mask5 =52 inputs ->32ReLU ->16ReLU ->1 logit;2241 trainable parameters. Geometry control same network with two extras0. Full HSV control uses identical crop and histogram-root similarity instead of cosine. Central HSV archival model uses a different central crop and is context only.',
 'Same517 original conservative labels325positive/192negative, same original geometry/history, same train/validation/test scene folds; four scenes train,two inner validate,one outer test. AdamW .001,weight_decay .001,batch64,max200,patience30. Weighted train BCE/unweighted validation BCE. Score cutoff .50/.60/.70/.80/.90/.95 chosen using inner validation F0.5, ties higher.',
 'All7 scenes previously inspected. Retrospective cross-scene development, not untouched independent validation. No-recovery pair collection differs from closed-loop recovery trajectories. Small and selectively clean labels omit many ambiguous crowded cases. Sigmoid score is not a calibrated identity probability.',
 '', 'PRIMARY SEED FULL TRACKING /2652 FRAMES',
 'method | FP | FN | IDSW | Frag | IDF1 | HOTA']
 for m,label in zip(METHODS,LABELS):
  q=pick(tracking,seed=20261124,model=m);lines.append(label+' | '+' | '.join(f'{q[k]:.4f}' if k in ['IDF1','HOTA'] else str(int(q[k])) for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']))
 lines+=['','PAIRED SEEDS / ReID minus geometry and same-crop full HSV', 'seed | reference | dFP | dFN | dIDSW | dFrag | dIDF1 | dHOTA']
 for q in deltas:lines.append(str(q['seed'])+' | '+q['reference']+' | '+' | '.join(f'{q[k]:+.4f}' if k in ['IDF1','HOTA'] else f'{q[k]:+.0f}' for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']))
 lines+=['','ALL SEED PAIR CLASSIFICATION / 517 pairs per method and seed','seed | model | TP FP FN TN | accepted precision | positive recall | accuracy']
 for q in pairseed:lines.append(f'{q["seed"]} | {q["model"]} | {q["TP"]} {q["FP"]} {q["FN"]} {q["TN"]} | {q["precision_pct"]:.2f}% | {q["recall_pct"]:.2f}% | {q["accuracy_pct"]:.2f}%')
 lines+=['Pair precision counts correct benchmark labels among accepted pairs; recall counts accepted positives among325 positives. Neither is whole-video physical identity accuracy. Pooled cross-fold AUROC is secondary since scores from different fold models need not be calibrated.',
 '', 'PRIMARY FIXED LOW-VISIBILITY RE-LINK COHORT /233 EVENTS', 'method | same ID | different ID | no post match | no anchor']
 for m in METHODS:
  q=pick(recovery,variant=m,gap_band='ALL');lines.append(m+' | '+' | '.join(str(q.get(k,0)) for k in ['same_ID','different_ID','no_post_match','no_anchor']))
 lines+=['Same baseline-anchored events, first post-gap CLEAR match within up to5 consecutive valid visible frames. First wrong match is different-ID, no later correction credited. Visibility<.3 is proxy for low visibility, not necessarily total occlusion.',
 '', 'EXPLORATORY PRIMARY PAIRED-SCENE BOOTSTRAP /5000',
 'Whole scenes resampled with exact Identity counts and HOTA alpha-level recombination, never chunk-score averaging. Fixed outputs; overlapping training folds, no retraining or selection-bias correction. Descriptive intervals, not independent generalization evidence.',
 'new minus reference | metric | delta | percentile95% interval']
 for q in ci:
  if q['metric'] in ['IDF1','HOTA','same_ID_pp']:lines.append(f'{q["variant"]} - {q["reference"]} | {q["metric"]} | {q["observed_delta"]:+.4f} | [{q["CI_low"]:+.4f},{q["CI_high"]:+.4f}]')
 lines+=['','မြန်မာလို လွယ်လွယ်ရှင်းပြချက်',
 'ဒီစမ်းသပ်မှုမှာ detector နဲ့ Kalman Filter ကို မပြောင်းပါ။ ပျောက်နေတဲ့ track နဲ့ low-score box ကို ပြန်ချိတ်မယ့် အဆင့်မှာပဲ pretrained person-ReID feature နဲ့ ကိုယ်ပိုင် train လုပ်တဲ့ MLP ကို သုံးပါတယ်။',
 'OSNet က လူပုံ crop ကို နံပါတ်၅၁၂လုံးရှိတဲ့ feature vector အဖြစ်ပြောင်းပေးပါတယ်။ Track ရဲ့ အတိတ်ပုံ feature နဲ့ လက်ရှိ box feature တူညီမှုကို MLP ထဲ geometry အချက်အလက်တွေနဲ့ ပေါင်းထည့်ပါတယ်။ OSNet ကို ဒီ experiment မှာ ပြန် train မလုပ်ပါ။',
 'IoU0.50 က candidate ဖြစ်ခွင့်စည်းမျဉ်းပါ။ MLP score cutoff က သီးခြားဖြစ်ပြီး validation scene ပေါ်မှာ ရွေးပါတယ်။ Score0.5ဆိုတာ လူတူနိုင်ခြေ50%အတိအကျလို့ အဓိပ္ပာယ်မရပါ။',
 'ရလဒ်အရ ReID MLP က geometry-only နဲ့ full-box HSV MLP ထက် IDF1/HOTA ကို seedသုံးခုလုံးမှာ အနည်းငယ်တိုးစေပါတယ်။ ဒါပေမယ့် မူလ recoveryမပါသော baseline ကို ပထမseedမှာပဲကျော်ပါတယ်။ ကျန်seedနှစ်ခုမှာမကျော်ပါ။ ID switchesလည်းအမြဲမလျော့ပါ။ ထို့ကြောင့် အပြည့်အဝဖြေရှင်းပြီးပြီလို့မဆိုနိုင်ပါ။',
 'လူတူတဲ့ pair ကို မှန်မှန်လက်ခံနိုင်သလား၊ လူမတူတာကို မှားမချိတ်ဘူးလား၊ video ထဲ ID ဆက်ထိန်းနိုင်သလား ဆိုတာ သီးခြားစစ်ရပါတယ်။ ပထမ seed တစ်ခုတည်းကြည့်ပြီး အောင်မြင်တယ်လို့ မပြောရပါ။',
 '', 'SOURCES', 'https://github.com/KaiyangZhou/deep-person-reid', 'https://github.com/KaiyangZhou/deep-person-reid/blob/f8cd150fdf77e8d9e1ed143b7f308c2c609ded50/docs/MODEL_ZOO.md', 'https://arxiv.org/abs/1905.00953']
 (OUT/'report.txt').write_text('\n'.join(lines)+'\n');plot(tracking,pairseed)
def plot(tracking,pairs):
 os.environ['MPLCONFIGDIR']='/private/tmp/bytetrack_audit_mpl';import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
 colors=['#8268AD','#D3923D','#138578']
 for ax,key in zip(axes,['IDSW','IDF1','HOTA']):
  for method,color,label in zip(['geometry_matched','hsv_full','mlp_reid'],colors,['Geometry MLP','Full-box HSV MLP','Frozen ReID + MLP']):
   rr=[q for q in tracking if q['model']==method];ax.plot(range(3),[q[key] for q in rr],'o-',label=label,color=color)
  ax.axhline(pick(tracking,seed=20261124,model='none')[key],color='#65758b',linestyle='--',label='No recovery baseline');ax.set_xticks(range(3),['Seed24','Seed25','Seed26']);ax.set_title(key+(' (lower better)' if key=='IDSW' else ' (higher better)'));ax.grid(alpha=.15);ax.legend(fontsize=8)
 fig.suptitle('Fixed IoU .50: all paired training seeds',weight='bold',fontsize=17);fig.savefig(OUT/'three_seed_comparison.png',dpi=180);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained');methods=['geometry_matched','hsv_full','mlp_reid'];xx=np.arange(3)
 for ax,key in zip(axes,['precision_pct','recall_pct']):
  for j,(m,col) in enumerate(zip(methods,colors)):
   values=[pick(pairs,seed=s,model=m)[key] for s in [20261124,20261125,20261126]];ax.bar(xx+(j-1)*.25,values,width=.24,color=col,label=m)
  ax.set_xticks(xx,['Seed24','Seed25','Seed26']);ax.set_ylim(0,105);ax.set_title('Accepted-pair precision' if key=='precision_pct' else 'Same-person pair recall');ax.legend(fontsize=8)
 fig.suptitle('517 held-out pair labels per seed; not physical identity certification',fontsize=14);fig.savefig(OUT/'same_person_pair_test.png',dpi=180);plt.close(fig)
def main():
 source=inspect.getsource(old.main);before="[('mlp','none'),('gru','none'),('mlp','iou_cardinal'),('gru','iou_cardinal'),('mlp','iou_tuned'),('gru','iou_tuned'),('gru','mlp')]";after="[('mlp_reid','geometry_matched'),('mlp_reid','hsv_full'),('mlp_reid','hsv_central_archive'),('mlp_reid','reid_tuned'),('mlp_reid','none')]";assert source.count(before)==1;source=source.replace(before,after).replace("for method in ['mlp','gru']:","for method in METHODS[1:]:")
 ns=dict(old.__dict__);ns.update(HERE=HERE,OUT=OUT,METHODS=METHODS,read=read,write=write,report=report);(HERE/'analysis_adapter.py').write_text(source);exec(compile(source,str(HERE/'analysis_adapter.py'),'exec'),ns);ns['main']()
if __name__=='__main__':main()
