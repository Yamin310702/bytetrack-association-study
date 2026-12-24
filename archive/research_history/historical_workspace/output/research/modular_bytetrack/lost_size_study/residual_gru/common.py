"""Frozen residual-GRU protocol: supervised geometry, no learned rejection gate."""
import csv,hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;STUDY=HERE.parent;PROJECT=STUDY.parent;ROOT=PROJECT.parent
OUT=HERE/'results';MODELS=HERE/'models';SOURCE=PROJECT/'yolov8n_study/results'
sys.path.insert(0,str(STUDY));sys.path.insert(0,str(PROJECT));sys.path.insert(0,str(PROJECT/'ambiguity_recovery'))
sys.path.insert(0,str(ROOT/'neural_recovery_reid'))
import reid_runtime as context
c=context.c
SEEDS=(20261130,20261201,20261202);GAINS=(0.,.25,.5,1.)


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
    previous=json.loads((STUDY/'mlp_matching/results/plan.json').read_text())
    files=[HERE/n for n in ['common.py','residual_features.py','residual_network.py','residual_tracker.py','prepare.py','train.py','test_residual.py']]
    files += [STUDY/'size_tracker.py',STUDY/'matching_geometry.py',PROJECT/'kalman.py',PROJECT/'assignment.py']
    return dict(date='2026-11-30',scope='Residual motion/size correction pilot on the same7 retrospective MOT17 half-validation windows/2652frames. Not a new independent benchmark.',
        folds=previous['folds'],seeds=list(SEEDS),model='GRU6->16, concat13 context ->32ReLU ->4 bounded residuals;2244parameters;last layer zero initialized',
        input='Last5 observed boxes/scores/ages and own Kalman predicted x/P; no candidate detection, current GT, IDs or future observations as features.',
        correction='Confirmed already-lost tracks only; matching center=F1center+gain*(dx*lastw,dy*lasth); matching size=last_size*exp(gain*dlogsize). No changes to Kalman x/P equations or raw detector output boxes.',
        bounds='dx/dy limited to +/-1 last width/height; log width/height correction +/-log2. Targets outside bounds retained and counted, not silently clipped/excluded.',
        training_data='F1 rollout. Owner must be CLEAR-matched at last_seen and >=2 consistent recent matches. Same owner GT exists now, marked pedestrian, visibility>=.30. Collect active AND actually-lost tracks; target uses GT current bbox, regardless of detector availability.',
        active_training_reference='For active examples, counterfactual lost-style reference uses KF center and last observed size. No GT or simulated input dropout affects F1 trajectory.',
        sampling='All real lost samples retained; active samples capped at5 per scene/track, then at most4*lost_count. Train only in4 training scenes; no fabricated trajectories.',
        validation='Inner2 scenes LOST samples only for checkpoint loss. Outer-test scene never used for scaler, optimizer, early stopping or gain selection.',
        optimization=dict(max_epochs=150,patience=20,batch_size=64,optimizer='AdamW',lr=.001,weight_decay=.001,
            loss='SmoothL1 over4 normalized residual targets +.001*mean(residual^2); training samples weighted to give equal total mass to active/lost groups',
            scaler='Train sampled rows only; valid history steps only; std floor.05,clip[-10,10]',
            epoch0='Zero-output initialization evaluated and eligible as best checkpoint; report if selection falls back to baseline'),
        gains=list(GAINS),gain_choice='Fresh whole-sequence inner-validation tracking: maximize combined Identity IDF1,thenHOTA,then fewerIDSW,then smallergain. gain0 explicitly disables correction; not an improvement.',
        outputs='F1 reference,zero initialized gain1 identity control,learned gain1 per seed,inner-tracking-selected gain per seed.7metrics variants;21trainedfold models.',
        constraints=previous['fixed_tracker_config'],GT='Offline regression labels/evaluation only',
        cautions=['GT frame absence is not automatically physical occlusion','Most examples may still be active observations','Motion/GT regression loss is not identical to identity continuity','No neural veto/classifier; IoU gates keep same numeric thresholds but learned geometry changes eligible edges'],
        source_sha256={str(p):sha(p) for p in files})


def freeze():
    OUT.mkdir(exist_ok=True);d=protocol();p=OUT/'plan.json'
    if p.exists():assert json.loads(p.read_text())==d,'Frozen residual protocol changed'
    else:save(p,d)
    return d


def verify():
    d=json.loads((OUT/'plan.json').read_text());assert d==protocol();return d
