"""Frozen four-architecture comparison on identical sampled real training rows."""
import csv,hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;STUDY=HERE.parent;PROJECT=STUDY.parent;ROOT=PROJECT.parent
EXPANDED=STUDY/'mlp_expanded';ORIGINAL=STUDY/'mlp_matching';OUT=HERE/'results';MODELS=HERE/'models'
SOURCE=PROJECT/'yolov8n_study/results';PREVIOUS=ORIGINAL
sys.path.insert(0,str(PROJECT));sys.path.insert(0,str(STUDY));sys.path.insert(0,str(PROJECT/'ambiguity_recovery'))
sys.path.insert(0,str(ROOT/'neural_recovery_reid'))
import reid_runtime as context
c=context.c
SEEDS=(20261129,20261130,20261201);THRESHOLDS=(.1,.2,.3,.4,.5,.6,.7,.8,.9,.95)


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
    old=json.loads((EXPANDED/'results/plan.json').read_text())
    for n in ['neural_tracker.py','learned_features.py','network.py']:assert sha(HERE/n)==sha(EXPANDED/n)
    files=[HERE/n for n in ['common.py','networks.py','network.py','neural_tracker.py','learned_features.py','train.py','test_models.py']]
    files += [ORIGINAL/'train.py',EXPANDED/'train.py',EXPANDED/'results/training_pairs.npz',ORIGINAL/'results/training_pairs.npz',STUDY/'size_tracker.py',STUDY/'matching_geometry.py',PROJECT/'kalman.py',PROJECT/'assignment.py']
    return dict(date='2026-11-29',scope='Four-model architecture comparison on existing 7 retrospective MOT17 half-validation windows,2652 frames; no new independent test data.',
        kinds=['mlp','gru','lstm','tcn'],folds=old['folds'],seeds=list(SEEDS),
        models=dict(mlp='Same 51 ->32 ReLU ->16 ReLU ->1 MLP,2209 params',
            gru='5x6 history ->1-layer unidirectional GRU hidden16; concat16 pair features ->16 ReLU ->1,1697 params',
            lstm='5x6 history ->1-layer unidirectional LSTM hidden16; same head,2081 params',
            tcn='5x6 history ->causal Conv1d6->16 k3 d1 ->causal Conv1d16->16 k3 d2,ReLU; last valid state +16 pair features ->16 ReLU ->1,1633 params'),
        fairness='Same observations, pair features, history length5, folds, exactly same sampled train indices for each fold/seed, train-only scaler, optimization/early stopping and cutoff policy. Capacities close but not identical; no per-architecture hyperparameter search.',
        train_sampling=old['train_sampling'],validation_test=old['validation_test'],training=old['training'],
        runtime=old['runtime'],candidate_gates_unchanged=True,scoring='All networks are learned veto gates; same IoU-ranked own Hungarian for surviving edges. No GT runtime input.',
        controls=['F1_reference','IoU_validation_gate'],checkpoints_expected=84,
        evaluation='Each of 4 architectures,3 seeds has fixed .50 AND inner-validation pair-F0.5 cutoffs:24 neural variants plus2 controls; all26 models run every frame; whole-sequence Identity/HOTA.',
        causal_history='GRU/LSTM use packed lengths, unidirectional; temporal CNN left padding only, reads last valid step; no future/padded history leakage.',
        caveats=old['caveats']+['Only54 positive lost pairs among233 target-domain labels remain; most added examples are active','Cutoff selection is pair F0.5, not tracking-metric tuning','No best model/seed is declared from outer-test outcomes'],
        source_sha256={str(p):sha(p) for p in files})


def freeze():
    OUT.mkdir(exist_ok=True);d=protocol();p=OUT/'plan.json'
    if p.exists():assert json.loads(p.read_text())==d,'Frozen architecture protocol changed'
    else:save(p,d)
    return d


def verify():
    d=json.loads((OUT/'plan.json').read_text());assert d==protocol();return d
