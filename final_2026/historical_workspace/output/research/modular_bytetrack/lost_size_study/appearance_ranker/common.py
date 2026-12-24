"""Frozen protocol for candidate-ranking residual MLP with a learned no-match head."""
import csv,hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;STUDY=HERE.parent;PROJECT=STUDY.parent;ROOT=PROJECT.parent;PROBE=STUDY/'appearance_probe'
OUT=HERE/'results';MODELS=HERE/'models';SOURCE=PROJECT/'yolov8n_study/results';FEATURES=PROBE/'results/features'
sys.path.insert(0,str(STUDY));sys.path.insert(0,str(PROJECT));sys.path.insert(0,str(PROJECT/'ambiguity_recovery'));sys.path.insert(0,str(ROOT/'neural_recovery_reid'))
import reid_runtime as context
c=context.c
SEEDS=(20261130,20261201,20261202);BIASES=(-.5,0.,.5,1.)

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2))
def read(p):return list(csv.DictReader(p.open()))
def write(p,rows):
 p.parent.mkdir(parents=True,exist_ok=True)
 if not rows:p.write_text('');return
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for q in rows for k in q)));w.writeheader();w.writerows(rows)
def protocol():
 old=json.loads((STUDY/'residual_gru/results/plan.json').read_text())
 paths=[HERE/n for n in ['common.py','rank_features.py','network.py','ranker_tracker.py','prepare.py','train.py','test_ranker.py','evaluation.py']]+[PROBE/'appearance_tracker.py',STUDY/'mlp_matching/train.py',PROJECT/'assignment.py',PROJECT/'kalman.py',STUDY/'matching_geometry.py']
 return dict(scope='Stage3 own ranking MLP on frozen current YOLOv8n/OSNet crops, same7 previously inspected MOT17 half-validation windows/2652frames, not pristine holdout.',folds=old['folds'],seeds=list(SEEDS),
 model='Pair18->32ReLU->16ReLU->1 residual; query9->16ReLU->1 no-match residual;1330 learned parameters, both final layers zero initialized. Frozen OSNet not trained.',
 prior='Pair logit=log(max(cosine,1e-8))-log(.8)+MLP_pair_residual; no-match logit=MLP_query_residual. Zero heads,bias0 dispatch exact original cosine.8/no-margin assignment.',
 features='Pair: EMA/last-high cosine,IoU,dx/w,dy/h,log size ratios,distance,detector score,gap/fps,gallery age/fps,last observation score,high flag,row/column cosine margins,log candidate count,KF sigmax/w,sigmay/h. Query: gap,age,lastscore,count,maxcos,top margin,maxIoU,sigmax/w,sigmay/h. GT/IDs/scene/future never inputs.',
 collection='Two fixed causal rollouts: F1 no extra pass, and cosine.8/no-margin appearance recovery. Same broad late-stage candidate pool and high-only gallery. Observer returns ignored. Both exports must byte-match archives. Exact duplicate group input/scene/candidate rows deduplicated across rollouts, provenance retained.',
 labels='Source last raw observation unique marked pedestrian GT IoU>=.5; all known recent history owners consistent. Current owner GT must exist with positive bbox, any visibility. Candidate unique marked pedestrian GT =>same-source positive/other-person negative. Ignored/ambiguous/no-GT candidates unknown; never guessed negatives.',
 partial_labels='Positive groups: >=1 known positive; unknown candidate logits excluded from loss denominator/target, retained as input/runtime competitors. No-match target allowed only for nonempty fully labeled groups with all candidates known other people. Partial-negative-only and unanchored queries excluded, never guessed no-match.',
 loss='Groupwise partial-label listwise cross entropy: logsumexp(known candidate logits + no-match) minus logsumexp(known positives), or minus no-match logit. Equal total positive/no-match training-group mass; unweighted validation loss. Each group equal within class.',
 training=dict(optimizer='AdamW',lr=.001,weight_decay=.001,batch_groups=32,max_epochs=200,patience=25,grad_clip=5,scaler='Training groups only, all their candidate features incl unknown;query features;std floor .05,clip10',epoch0='Appearance prior zero-head checkpoint eligible; explicitly report zero-head fallbacks'),
 runtime='Replace extra late-stage recovery scoring/unmatched choice only. Same own KF, original stages, broad geometry<=2,size ratio[.25,4],unused detections,past high-only gallery. No fixed cosine floor/margin for learned model; learned odds with explicit Hungarian unmatched dummy0. No GRU correction.',
 biases=list(BIASES),selection='Each fold4train/2inner-validation/1outer-test. Checkpoint chosen on inner listwise loss. Inner whole-scene tracking chooses among learned biases[-.5,0,.5,1], appearance prior, F1 fallback by IDF1,HOTA,fewerIDSW,prefer baseline ties,then higher bias. Never outer score selection.',
 outputs='Four references F1,cosine.8/no-margin matched prior,cosine.8/margin.05,previous appearance inner-selected;3seeds fixedbias0 and inner-selected pipeline =10methods;21 trained checkpoints.',
 caution='Unknown logits excluded from training loss may still win runtime; pair softmax not calibrated identity probability. Data selection/closed-loop covariate shift remain limitations. No best outer-seed cherry-picking.',
 sources={str(p):sha(p) for p in paths})
def freeze():
 d=protocol();p=OUT/'plan.json'
 if p.exists():assert json.loads(p.read_text())==d,'Frozen ranker protocol changed'
 else:save(p,d)
 return d
def verify():
 d=json.loads((OUT/'plan.json').read_text());assert d==protocol();return d
