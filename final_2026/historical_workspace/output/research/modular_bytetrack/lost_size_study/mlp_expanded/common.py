"""Expanded real-pair training; identical runtime MLP and held-out target pairs."""
import csv,hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;STUDY=HERE.parent;PROJECT=STUDY.parent;ROOT=PROJECT.parent
PREVIOUS=STUDY/'mlp_matching';OUT=HERE/'results';MODELS=HERE/'models';SOURCE=PROJECT/'yolov8n_study/results'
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
    old=json.loads((PREVIOUS/'results/plan.json').read_text())
    for f in ['neural_tracker.py','network.py','learned_features.py']:
        assert sha(HERE/f)==sha(PREVIOUS/f),'Runtime/architecture/features must be identical'
    files=[HERE/n for n in ['common.py','collection_tracker.py','neural_tracker.py','network.py','learned_features.py','prepare.py','train.py']]
    files += [STUDY/'size_tracker.py',STUDY/'matching_geometry.py',PROJECT/'kalman.py',PROJECT/'assignment.py',PREVIOUS/'train.py',PREVIOUS/'results/training_pairs.npz']
    for p in [STUDY/'size_tracker.py',STUDY/'matching_geometry.py',PROJECT/'kalman.py',PROJECT/'assignment.py']:
        assert sha(p)==old['source_sha256'][str(p)]
    return dict(date='2026-11-29',scope='Training-data expansion on same seven previously inspected MOT17 windows/2652 frames; not new independent scenes or manual identity labels.',
        folds=old['folds'],seeds=list(SEEDS),model=old['model'],treatment='Expanded TRAINING pairs only: real eligible active-high and active-low pairs plus the original lost-high/recovery pairs.',
        runtime='Byte-identical neural_tracker.py/network.py/learned_features.py to the first MLP pilot; learned gate applies only to confirmed lost high/recovery pairs. No active runtime gating, no proposal widening.',
        labels=old['labels'],label_quality='Conservative rules unchanged. Ignored/multiple/unanchored cases remain excluded and are counted, not fabricated as negatives.',
        train_sampling='Per fold: all training-scene negatives and all lost positives retained. Active positives capped at five per (scene,track) then at most 4*negative_count minus lost_positive_count, selected using prescribed seed before training. This reduces repeated easy frames.',
        validation_test='Exactly the original 233 lost-only pairs for inner-validation/outer-pair tests. Expanded rows from validation/test scenes NEVER used for training/scaler/early stop/cutoffs.',
        fixed_tracker_config=old['fixed_tracker_config'],training=old['training'],controls=old['controls'],
        comparison='All three seeds and both fixed .50/inner-validation cutoffs reported. Previous small-data run archived as a reference; no best-seed selection.',
        caveats=old['caveats']+['More correlated observations from existing scenes do not equal new independent identities or scenes','Active examples differ from lost-track target distribution'],
        GT=old['GT'],source_sha256={str(p):sha(p) for p in files})


def freeze():
    OUT.mkdir(exist_ok=True);d=protocol();p=OUT/'plan.json'
    if p.exists():assert json.loads(p.read_text())==d,'Frozen expanded-data protocol changed'
    else:save(p,d)
    return d


def verify():
    d=json.loads((OUT/'plan.json').read_text());assert d==protocol();return d
