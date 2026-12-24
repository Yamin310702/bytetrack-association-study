"""Shared local paths, frozen pilot protocol and audited evaluator access."""
import csv,hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;STUDY=HERE.parent;PROJECT=STUDY.parent;ROOT=PROJECT.parent
OUT=HERE/'results';MODELS=HERE/'models';SOURCE=PROJECT/'yolov8n_study/results'
sys.path.insert(0,str(PROJECT));sys.path.insert(0,str(STUDY));sys.path.insert(0,str(PROJECT/'ambiguity_recovery'))
sys.path.insert(0,str(ROOT/'neural_recovery_reid'))
import reid_runtime as context
c=context.c
SEEDS=(20261129,20261130,20261201)
THRESHOLDS=(.1,.2,.3,.4,.5,.6,.7,.8,.9,.95)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2))
def read(p):return list(csv.DictReader(p.open()))
def write(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    if not rows:p.write_text('');return
    keys=list(dict.fromkeys(k for q in rows for k in q))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def protocol():
    split=json.loads((c.ARCHIVE/'split_info.json').read_text());scenes=list(split);folds=[]
    for k,test in enumerate(scenes):
        val=[scenes[(k+1)%7],scenes[(k+2)%7]]
        folds.append(dict(test=test,validation=val,training=[s for s in scenes if s not in val+[test]]))
    files=[HERE/n for n in ['common.py','neural_tracker.py','learned_features.py','network.py','prepare.py','train.py']]
    files += [STUDY/'size_tracker.py',STUDY/'matching_geometry.py',PROJECT/'assignment.py',PROJECT/'kalman.py']
    original=json.loads((STUDY/'results/plan.json').read_text())['source_sha256']
    for f in [STUDY/'size_tracker.py',STUDY/'matching_geometry.py',PROJECT/'assignment.py',PROJECT/'kalman.py']:
        assert sha(f)==original[str(f)]
    return dict(date='2026-11-29',scope='First neural-gate pilot on current YOLOv8n/own F1. All seven previously inspected MOT17 half-validation windows,2652 frames. Retrospective, no pristine holdout claim.',
        folds=folds,seeds=list(SEEDS),model='Own 51 -> 32 ReLU -> 16 ReLU -> 1 logit MLP; 2209 trainable parameters',
        treatment='Learned veto on already-eligible confirmed lost-track pairs, high and extra gap1 recovery only. IoU scores/cardinality-first Hungarian objective remain unchanged for surviving edges. Not a neural box regressor or end-to-end detector.',
        proposal='Unchanged F1 proposal gates highIoU .30 / lowIoU .50, same last-size matching geometry. A network cannot recover pairs excluded before scoring. Closed-loop trajectories can change later actual candidates.',
        fixed_tracker_config='high .60, low .10, highIoU .30, lowIoU .50, gap1 ON, hold_lost_size ON, margin OFF, max_missed=scene FPS',
        controls=['F1_reference','IoU_validation_gate','MLP_fixed050_per_seed','MLP_validation_gate_per_seed'],
        labels='Conservative baseline F1 rollout: source owner must have CLEAR match at last_seen and >=2 consistent recent matched observations; target unique marked pedestrian at IoU>=.50 = same owner positive / other owner negative; no valid support negative; ignored or multiple support excluded.',
        history='Last five observed raw boxes/scores/times; all times strictly before current frame; current candidate geometry/score and predicted uncertainty. No GT IDs, scene IDs or future data as model features.',
        training=dict(max_epochs=150,patience=20,batch_size=64,optimizer='AdamW',lr=.001,weight_decay=.001,
            loss='BCEWithLogitsLoss; pos_weight=negative/positive train count clipped .2..20',
            early_stop='Unweighted inner-validation BCE; no outer-test use',
            scaling='Training scenes only; valid-history steps only; std floor .05; clip [-10,10]',
            cutoffs=list(THRESHOLDS),threshold_selection='Inner-validation pair F0.5, tie higher cutoff. IoU gate uses same labels/grid. Fixed .50 MLP is separately reported; sigmoid not assumed calibrated.'),
        evaluation='Full closed-loop OOF scene replay, whole-sequence audited CLEAR/Identity/HOTA, then combine_sequences; never chunk averages. Report all seeds and regressions.',
        caveats=['Small/imbalanced conservative labels may miss difficult source-owner/ignored cases',
                 'Training pairs collected under F1, learned rollouts may shift feature distribution',
                 'F1 itself was developed using these scenes; neural train/test separation does not remove all retrospective bias',
                 'No GRU is trained in this first MLP experiment; no claim that an NN must improve tracking'],
        GT='Offline labels/evaluation only. Runtime model input is feature tensors from current/past detections.',
        source_sha256={str(f):sha(f) for f in files})


def freeze():
    OUT.mkdir(exist_ok=True);plan=protocol();p=OUT/'plan.json'
    if p.exists():assert json.loads(p.read_text())==plan,'Frozen neural protocol changed'
    else:save(p,plan)
    return plan


def verify():
    plan=json.loads((OUT/'plan.json').read_text());assert plan==protocol();return plan
