"""Loss-weight-only neural experiment; immutable epoch4 controls from V8."""
from pathlib import Path
import sys,json,os
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[name]='1'
HERE=Path(__file__).resolve().parent
V8=HERE.parent/'epoch_v8'
sys.path.insert(0,str(V8))
import study as prior
from safe_eval import evaluate
sys.path.insert(0,str(HERE))
import torch,numpy as np
OUT=HERE/'results'
SEEDS=prior.SEEDS;WEIGHTS=[1,10,100];EPOCHS=4
D=prior.D
JointModel,load=prior.JointModel,prior.load
save,write,digest=prior.save,prior.write,prior.digest
split=prior.split

def folder(seed,weight):return OUT/'models'/f's{seed}_l{weight:03d}'
def checkpoint(seed,weight):return prior.checkpoint(seed,4) if weight==10 else folder(seed,weight)/'final.pt'
def freeze():
    plan=dict(task='Same own shared YOLOv8+motion model; test loss balance only, not target/data changes.',
        seeds=SEEDS,weights=WEIGHTS,epochs=EPOCHS,epoch_basis='Epoch4 fixed before this sweep, from prior mean validation IDF1; previously explored data, not independent selection.',
        architecture='Identical V7 JointModel:trainable shared backbone/neck/Detect,16034parameter own temporal head;BN running stats+DFL fixed.',
        loss='Ldet + lambda*(SmoothL1_beta.1(delta,target)+.01*mean(delta^2));lambda1/10/100. Alpha1 at inference for primary comparison.',
        optimizer='Exactly V8:AdamW detector1e-5/head1e-4,wd1e-4,clip10;constant LR;single-thread deterministic algorithms.',
        training='Same240trainpairs2455transitions04/05/11,simulated gaps1/2/4/8;same per-seed initialization and shuffle;no augmentation/data/target/architecture changes.',
        controls='Reuse V8 lambda10 epoch4 checkpoints all3seeds;3-step replay confirms same code/optimizer math. Reuse validated exports where matching checkpoint hash exists;otherwise infer fresh.6new runs +3reused controls.',
        validation='09/13:56pairs206targets for losses;full636frames each9models motionoff/on,18methods. Joint objective numbers across lambda are not directly comparable.',
        selection='Per seed lambda by alpha1 full validation IDF1,HOTA,fewerIDSW,prefer10tie,smallerlambda tie;no alpha or epoch tuning.',
        evaluation='After freezing all3choices,test only lambda10 controls and selected lambda eachseed,off/on,full625frames02/10;no complete test-weight sweep.',
        metrics='V8 explicit-new-allocation safe TrackEval Identity;every method/scene IDTP/IDFP/IDFN independently verified by max-overlap assignment. Full sequences, no chunk averages.',
        source_inventory_sha256=digest(prior.base.prior.source.OUT/'data_inventory.json'),scaler_sha256=digest(prior.base.prior.source.OUT/'scaler.json'),warm_sha256=digest(prior.base.WARM),
        control_checkpoints={str(seed):digest(prior.checkpoint(seed,4)) for seed in SEEDS},
        source_code_sha256={str(p.relative_to(HERE.parent)):digest(p) for p in [prior.V7/'network.py',prior.V7/'setup.py',V8/'safe_eval.py']},
        scope='Exploratory development,three seeds,previously inspected scenes;no pristine independent generalization or significance claim. This does not test new identity targets or solve missing detections.')
    path=OUT/'plan.json'
    if path.exists():assert json.loads(path.read_text())==plan
    else:save(path,plan)
    return plan

def validation(model,weight):
    v=prior.validation(model)
    v['validation_objective_at_weight']=v['validation_detection']+weight*v['validation_motion']
    v['validation_common_objective_at10']=v.pop('validation_joint')
    return v
if __name__=='__main__':freeze();print(OUT/'plan.json')
