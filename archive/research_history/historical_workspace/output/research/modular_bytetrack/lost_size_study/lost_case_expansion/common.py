"""Predeclared all-lost audit and two-data-arm neural experiment."""
import csv,hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;STUDY=HERE.parent;PROJECT=STUDY.parent;ROOT=PROJECT.parent
PREVIOUS=STUDY/'residual_gru';OUT=HERE/'results';MODELS=HERE/'models';SOURCE=PROJECT/'yolov8n_study/results'
sys.path.insert(0,str(STUDY));sys.path.insert(0,str(PROJECT));sys.path.insert(0,str(PROJECT/'ambiguity_recovery'));sys.path.insert(0,str(ROOT/'neural_recovery_reid'))
import reid_runtime as context
c=context.c
SEEDS=(20261130,20261201,20261202,20261203,20261204);GAINS=(0.,.25,.5,1.);ARMS=('actual','gap_augmented');GAPS=(2,3,5,9,17,31)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2))
def read(p):return list(csv.DictReader(p.open()))
def write(p,rows):
 p.parent.mkdir(parents=True,exist_ok=True)
 if not rows:p.write_text('');return
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for q in rows for k in q)));w.writeheader();w.writerows(rows)
def protocol():
 old=json.loads((PREVIOUS/'results/plan.json').read_text())
 files=[HERE/n for n in ['common.py','prepare.py','train.py','residual_tracker.py','residual_features.py','residual_network.py','test_residual.py']]+[PREVIOUS/'train.py',STUDY/'mlp_matching/train.py',STUDY/'size_tracker.py',STUDY/'matching_geometry.py',PROJECT/'kalman.py',PROJECT/'assignment.py']
 return dict(scope='All retained confirmed lost states and all lost episodes in 7 previously inspected MOT17 half-validation windows,2652frames. Not all MOT17 frames and not pristine holdout.',folds=old['folds'],seeds=list(SEEDS),arms=list(ARMS),gains=list(GAINS),
 model='Unchanged 2244-parameter residual GRU and causal5-observation history /13 KF context. Only lost association geometry changes. No appearance/identity classifier.',
 audit='Every pre-matching lost state including unlabeled, every post-frame lost state including first missing frame, and every episode through recovery/expiry/window-end. All GT annotation absences explicitly distinguished from physical occlusion.',
 labels='Offline unique marked pedestrian GT IoU>=.5 on last raw observed box, reject ignored overlap>=.5 or multi-GT support. Any known history owner differing from last owner excluded. One anchored observation allowed. Current owner GT must exist with positive bbox, any visibility including0. Never guess labels for unknown sources.',
 actual_data='Every labelable actual lost state; no active examples in the two new training arms. All unlabelable states retained in audit but never assigned a guessed training target.',
 gap_augmentation=dict(anchor='After unchanged F1 updates, confirmed tracked history>=2, anchor frame divisible by5, uniquely consistent owner.',prediction_steps=list(GAPS),process='Copy KF at anchor, withhold all subsequent observations, predict up to max_missed+1. Use only anchor/past features. Current/future GT used solely as residual label. Distinguish simulated samples from actual lost events.'),
 sampling='Actual arm all real labelable lost samples. Augmented arm same actual samples plus training-scene simulated gaps, cap4 samples per scene/track/gapbucket then total simulated<=4*actual count. Per-group loss equal mass for actual/simulated. All training rows retained in manifest.',
 optimization=dict(max_epochs=200,patience=25,batch_size=64,lr=.001,weight_decay=.001,optimizer='AdamW',loss='SmoothL1+ .001 mean residual squared; real-only equal weights, augmented groups equal total weight',scaler='Train-selected rows only, stdfloor.05 clip10',checkpoint='Inner actual-lost regression loss; zero-output epoch0 eligible'),
 selection='For each arm/seed/fold, choose checkpoint by actual lost regression on2 inner scenes. Replay gains0,.25,.5,1 on full2 inner scenes. Select arm+gain by combined IDF1,thenHOTA,then fewerIDSW,then smaller gain,then actual arm. Never select using outer test. Five seed means/ranges not CI. No best outer-seed selection.',
 evaluation='F1 reference+5actual gain1+5augmented gain1+5inner-selected arm/gain=16 methods /42432frame rows. 70 trained checkpoints. Metrics combined whole-sequence using evaluators; no frame/chunk average IDF1/HOTA.',
 caution='Expanded supervision and two-arm search remain retrospective research. Cannot guarantee a best model globally. Report correction-off and epoch0 fallbacks, all seeds and FP/FN/IDSW/Frag.',
 source_sha256={str(p):sha(p) for p in files})
def freeze():
 d=protocol();p=OUT/'plan.json'
 if p.exists():assert json.loads(p.read_text())==d,'Frozen protocol changed'
 else:save(p,d)
 return d
def verify():
 d=json.loads((OUT/'plan.json').read_text());assert d==protocol();return d
