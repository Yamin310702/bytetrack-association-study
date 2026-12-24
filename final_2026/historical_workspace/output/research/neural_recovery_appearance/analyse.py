"""Pair discrimination AND whole tracking; report all three paired training seeds."""
import csv,importlib.util,inspect,json,os,sys
from pathlib import Path
import numpy as np
import appearance_runtime as a
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';c=a.c
spec=importlib.util.spec_from_file_location('hsv_neural_analysis_base',ROOT/'neural_recovery_study/analyse.py');old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
METHODS=['none','mlp_archive','geometry_matched','hsv_tuned','mlp_hsv'];LABELS=['No recovery','Previous MLP','Matched geometry MLP','IoU + HSV tuned','MLP + HSV'];COLORS=['#2463A0','#A4AFBB','#8268AD','#D3923D','#138578']
def read(name):return list(csv.DictReader((OUT/name).open()))
def select(rows,**kwargs):return next(q for q in rows if all(q[k]==v for k,v in kwargs.items()))
def write(name,rows):
 if rows:c.c.write(OUT/name,rows)
 else:(OUT/name).write_text('')

def summarize_pairs(root):
 rows=list(csv.DictReader((root/'outer_pair_predictions.csv').open()));stats=[]
 for method in ['geometry_matched','mlp_hsv','hsv_tuned']:
  rr=[q for q in rows if q['model']==method];y=np.array([int(q['label']) for q in rr]);s=np.array([float(q['score']) for q in rr]);cut=np.array([float(q['threshold']) for q in rr]);yes=s>=cut;tp=int(np.sum(yes&(y==1)));fp=int(np.sum(yes&(y==0)));fn=int(np.sum(~yes&(y==1)));tn=int(np.sum(~yes&(y==0)))
  q=dict(model=method,N=len(y),TP=tp,FP=fp,FN=fn,TN=tn,accepted_precision_pct=100*tp/max(1,tp+fp),same_person_recall_pct=100*tp/max(1,tp+fn),accuracy_pct=100*(tp+tn)/len(y),balanced_accuracy_pct=50*(tp/max(1,tp+fn)+tn/max(1,tn+fp)))
  if method!='hsv_tuned':
   ps=np.array([float(q['permuted_appearance_score']) for q in rr]);q['permuted_appearance_accuracy_pct']=100*float(np.mean((ps>=cut)==(y==1)))
  stats.append(q)
 return stats

def report_hsv(recovery,ci,stagecounts):
 combined=read('combined_metrics.csv');pairseed=[];trackingseed=[];delta_rows=[]
 for seed,root in [(20261124,OUT),(20261125,OUT/'seed20261125'),(20261126,OUT/'seed20261126')]:
  for q in summarize_pairs(root):pairseed.append(dict(seed=seed,**q))
  metrics=list(csv.DictReader((root/'combined_metrics.csv').open()))
  for method in ['geometry_matched','mlp_hsv']:
   q=select(metrics,variant=method);trackingseed.append(dict(seed=seed,model=method,**{k:float(q[k]) for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']}))
  geom=select(metrics,variant='geometry_matched');hsv=select(metrics,variant='mlp_hsv');delta_rows.append(dict(seed=seed,**{k:float(hsv[k])-float(geom[k]) for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']}))
 write('three_seed_pair_metrics.csv',pairseed);write('three_seed_tracking_metrics.csv',trackingseed);write('three_seed_appearance_effect.csv',delta_rows)
 lines=['MLP SAME-PERSON ASSOCIATION TEST: FIXED IoU .50 + HSV APPEARANCE','',
  'RESULT: HSV appearance contains useful color signal, and primary-seed tracking improves over the matched geometry model. However the gain is seed-sensitive and held-out pair classification does not consistently improve. This is NOT a reliable person-identity verifier or an established overall improvement.',
  '', 'EXPERIMENT',
  'Same seven inspected MOT17 half-validation windows /2652 frames. Original recovery IoU .50 retained. Same517 labels (325 positive/192 negative), original geometry/history features, exact same train/validation/test scene folds, and unchanged detector/Kalman/high-stage/lifecycle.',
  'Networks: both52->32 ReLU->16 ReLU->1 (2241 parameters). Geometry control has two appearance input slots fixed to0. HSV model uses Bhattacharyya color similarity and valid flag. Matched models share initialization/shuffle seed within each fold, training hyperparameters and validation cutoff-selection procedure.',
  'Features come only from YOLO detection crops. HSV histogram8x4x4 from central60% width/15%-85% height. Past track color template uses high-score EMA .90/.10 updates; low-score boxes do not overwrite it. No GT boxes or identity labels enter cropping/templates/inference.',
  'This is a simple color appearance baseline, not a pretrained deep person ReID embedding. Similar clothes, background/occlusion contamination and stale templates can confuse it.',
  'Primary seed base20261124. Two additional fixed seeds20261125/26 were added as post-primary robustness checks; every seed is reported, no best seed selected. Each seed has seven outer folds /14 trained models. Total42 NEW checkpoints, all original models preserved.',
  '', 'WHAT SAME PERSON MEANS HERE',
  'Training labels are the previous conservative benchmark-association labels: source track most recent earlier CLEAR-matched GT equals unique candidate supported GT -> positive; other/no supported valid GT -> negative. Ambiguous GT overlaps and unclean source history excluded. This is not face recognition, real-world identity certification or calibrated same-person probability.',
  '', 'HELD-OUT PAIR CLASSIFICATION — PRIMARY SEED,517 conservative pairs',
  'Each outer-test pair uses the model/cutoff trained/selected without that scene. Values do not cover the crowded ambiguous pairs excluded from labels. They are not full tracking accuracy.',
  'model | TP | FP | FN | TN | precision among accepted pairs | recall of positive pairs | all-pair accuracy']
 for method in ['geometry_matched','mlp_hsv','hsv_tuned']:
  q=next(q for q in pairseed if q['seed']==20261124 and q['model']==method);lines.append(f'{method} | {q["TP"]} | {q["FP"]} | {q["FN"]} | {q["TN"]} | {q["accepted_precision_pct"]:.2f}% | {q["same_person_recall_pct"]:.2f}% | {q["accuracy_pct"]:.2f}%')
 lines+=['Precision85.06% for primary MLP+HSV means148 of174 accepted benchmark pairs are positive. It does NOT mean85.06% person identification accuracy: it recalls only148/325 positive pairs (45.54%), and misses177. The matched geometry model has slightly higher primary pair precision/recall. Pair classifier filtering and closed-loop tracking are different evaluations.',
  '', 'PRIMARY-SEED CLOSED-LOOP TRACKING',
  'method | FP | FN | IDSW | Frag | IDF1 | HOTA']
 for method,label in zip(METHODS,LABELS):
  q=select(combined,variant=method);lines.append(label+' | '+' | '.join(f'{float(q[k]):.4f}' if k in ['IDF1','HOTA'] else q[k] for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']))
 lines+=['','ALL THREE PAIRED SEEDS — DO NOT SELECT ONLY PRIMARY RESULT',
  'seed | geometry IDSW -> HSV IDSW | geometry IDF1 -> HSV IDF1 | geometry HOTA -> HSV HOTA']
 for seed in [20261124,20261125,20261126]:
  g=next(q for q in trackingseed if q['seed']==seed and q['model']=='geometry_matched');h=next(q for q in trackingseed if q['seed']==seed and q['model']=='mlp_hsv');lines.append(f'{seed} | {g["IDSW"]:.0f} -> {h["IDSW"]:.0f} | {g["IDF1"]:.4f} -> {h["IDF1"]:.4f} | {g["HOTA"]:.4f} -> {h["HOTA"]:.4f}')
 for method in ['geometry_matched','mlp_hsv']:
  rr=[q for q in trackingseed if q['model']==method];lines.append(method+' mean across three seeds: '+', '.join(k+' '+f'{np.mean([q[k] for q in rr]):.4f}' for k in ['FP','FN','IDSW','Frag','IDF1','HOTA']))
 lines+=['The third seed regresses in IDSW/IDF1/HOTA. Primary improvement should not be presented as stable superiority. Three seeds and seven previously inspected scenes are still a small retrospective study.',
  '', 'PRIMARY-SEED OCCLUSION/LOW-VISIBILITY RE-LINK',
  'Same233 baseline-anchored events, first post-gap CLEAR match within up to5 consecutive valid/visible frames; no-anchor outcomes remain in denominator. Low visibility is not necessarily total occlusion.',
  'method | same ID /233 | same-ID %']
 for method,label in zip(METHODS,LABELS):
  q=select(recovery,variant=method,gap_band='ALL');lines.append(f'{label} | {q.get("same_ID",0)}/233 | {q["same_ID_pct"]:.2f}%')
 lines+=['','EXPLORATORY PRIMARY-SEED PAIRED SCENE BOOTSTRAP',
  '5000 fixed-output whole-scene resamples; exact Identity counts/HOTA alpha-level recombination, no chunk-score averaging. Models not retrained; folds share training scenes. Does not include full training uncertainty, correct development-selection bias or provide independent validation.',
  'new minus reference | metric | delta | percentile95% interval']
 for q in ci:
  if q['metric'] in ['IDF1','HOTA','same_ID_pp']:lines.append(f'{q["variant"]} - {q["reference"]} | {q["metric"]} | {q["observed_delta"]:+.4f} | [{q["CI_low"]:+.4f}, {q["CI_high"]:+.4f}]')
 lines+=['','RECOMMENDATION',
  'The experiment confirms the fixed-gate learned association pipeline can consume visual cues, but simple HSV has not consistently improved held-out same-person pair decisions. Preserve all baselines. A next distinct test can use frozen pretrained person-ReID embeddings as appearance input while keeping graph/splits/model training fixed; no claim that it will improve results.',
  '', 'မြန်မာလို ရှင်းလင်းချက်',
  'IoU gate ကို0.50 မှာထားပြီး MLP ထဲ HSV color similarity ထည့်စမ်းထားပါတယ်။ Model က track နဲ့ box ကို လူတူလို့ ချိတ်သင့်သလားဆိုတဲ့ score ထုတ်ပါတယ်။ လူတစ်ယောက်ရဲ့ နာမည်/အမှန်တကယ် identity ကို အတည်ပြုတာမဟုတ်ပါ။',
  'Appearance မပါသော MLP နဲ့ ပါသော MLP ကို architecture တူ၊ seed တူ၊ labels517ခုတူ၊ scene splits တူအောင်ထားပါတယ်။ GT က training labels နဲ့ offline evaluation အတွက်သာ ဖြစ်ပါတယ်။',
  'ပထမ seed မှာ geometry-only IDSW266ကနေ HSV ထည့်တော့200အထိလျော့ပြီး IDF1/HOTA တိုးပါတယ်။ ဒါပေမယ့် အခြားseedနှစ်ခုကိုပါစစ်တော့ တစ်ခုမှာအနည်းငယ်တိုးတက်ပြီး နောက်တစ်ခုမှာအနည်းငယ်ကျပါတယ်။ ဒါကြောင့် အကောင်းဆုံးseedတစ်ခုကိုသာပြပြီး အမြဲပိုကောင်းတယ်လို့မဆိုပါ။',
  'လူတူတဲ့pairကို ခွဲတဲ့ test မှာ HSV MLP က လက်ခံထားတဲ့174pairsထဲ148ခု မှန်ပါတယ်။ ဒါပေမယ့် positive325ခုထဲ148ခုသာလက်ခံပြီး177ခုကို လွတ်သွားပါတယ်။ ဒါကို85%person-identification accuracyလို့ မပြောရပါ။',
  'ဒီစမ်းသပ်မှုက အရောင်featureနဲ့ own-trained MLP association test ပါ။ Pretrained deep person ReID မဟုတ်ပါ။ အရောင်တူတဲ့လူတွေ၊ ကွယ်နေတဲ့cropတွေနဲ့ templateမှားနိုင်မှုတွေ ရှိနေပါတယ်။',
  '', '교수님께 설명하기',
  '“IoU gate는0.50으로 고정하고, 같은 구조의 MLP에 색상 유사도를 추가했습니다. 첫 seed에서는 tracking 지표가 좋아졌지만, 세 가지 seed에서 항상 좋아지지는 않았습니다. 또한 정답 pair를 구분하는 성능도 일관되게 좋아지지는 않았습니다. 이번 결과는 간단한 HSV 특징을 사용한 pilot이고, 신뢰할 수 있는 사람 재식별 모델이라고 말할 단계는 아닙니다.”']
 (OUT/'report.txt').write_text('\n'.join(lines)+'\n');plot(combined,trackingseed,pairseed)

def plot(combined,trackingseed,pairseed):
 os.environ['MPLCONFIGDIR']='/private/tmp/bytetrack_audit_mpl';import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
 fig,axes=plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
 for ax,key in zip(axes,['IDSW','IDF1','HOTA']):
  for method,color,label in [('geometry_matched','#8268AD','Geometry-only'),('mlp_hsv','#138578','MLP + HSV')]:
   rr=[q for q in trackingseed if q['model']==method];ax.plot(range(3),[q[key] for q in rr],'o-',label=label,color=color)
  ax.set_xticks(range(3),['Seed24','Seed25','Seed26']);ax.set_title(key+(' ↓' if key=='IDSW' else ' ↑'));ax.legend(fontsize=8);ax.yaxis.grid(True,alpha=.15)
 fig.suptitle('IoU .50: appearance improvement depends on training seed',fontsize=17,weight='bold');fig.savefig(OUT/'three_seed_comparison.png',dpi=180);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
 for ax,key in zip(axes,['accepted_precision_pct','same_person_recall_pct']):
  rr=[q for q in pairseed if q['seed']==20261124];ax.bar(range(3),[q[key] for q in rr],color=['#8268AD','#138578','#D3923D']);ax.set_xticks(range(3),['Geometry MLP','MLP + HSV','IoU + HSV'],rotation=15);ax.set_ylim(0,105);ax.set_title('Accepted-pair precision ↑' if key.startswith('accepted') else 'Same-person pair recall ↑')
  for i,q in enumerate(rr):ax.text(i,q[key]+2,f'{q[key]:.1f}%',ha='center')
 fig.suptitle('Primary seed: conservative held-out pair labels, not identity certification',fontsize=14,weight='bold');fig.savefig(OUT/'same_person_pair_test.png',dpi=180);plt.close(fig)

def main():
 source=inspect.getsource(old.main);before="[('mlp','none'),('gru','none'),('mlp','iou_cardinal'),('gru','iou_cardinal'),('mlp','iou_tuned'),('gru','iou_tuned'),('gru','mlp')]";after="[('mlp_hsv','geometry_matched'),('mlp_hsv','mlp_archive'),('mlp_hsv','hsv_tuned'),('mlp_hsv','none'),('geometry_matched','mlp_archive'),('hsv_tuned','none')]";assert source.count(before)==1;source=source.replace(before,after).replace("for method in ['mlp','gru']:","for method in ['geometry_matched','mlp_hsv','hsv_tuned']:").replace('all_48_metric_rows_reverified','all_40_metric_rows_reverified')
 ns=dict(old.__dict__);ns.update(HERE=HERE,OUT=OUT,METHODS=METHODS,read=read,write=write,report=report_hsv);(HERE/'analysis_adapter.py').write_text(source);exec(compile(source,str(HERE/'analysis_adapter.py'),'exec'),ns);ns['main']()
if __name__=='__main__':main()
