"""Only training duration changes; V7 source/results remain unchanged."""
from pathlib import Path
import sys,json,os
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
HERE=Path(__file__).resolve().parent
V7=HERE.parent/'joint_v7'
sys.path.insert(0,str(V7))
import setup as base
from network import JointModel,load
from train import validation
sys.path.insert(0,str(HERE))
import torch,numpy as np
OUT=HERE/'results'
SEEDS=base.SEEDS
EPOCHS=[1,2,4,8,12]
MAX_EPOCHS=12
D=base.prior.source_data
save,write,digest=base.save,base.write,base.digest

def freeze():
    plan=dict(task='Fixed-duration epoch sweep of exactly the same own V7 shared detection-motion model.',
        seeds=SEEDS,epochs=EPOCHS,max_epochs=MAX_EPOCHS,early_stopping=False,
        architecture='Unchanged V7 JointModel,16034motion-head parameters,shared YOLOv8 backbone/neck/detect trainable;BN running stats and DFL fixed.',
        initialization='Same warm V2 detector + zero-output new motion head; identical per-seed V7 initialization/shuffle. Retrain prefix because old checkpoints lack optimizer state.',
        optimizer='AdamW detector1e-5/head1e-4,wd1e-4,clip10;constant learning rates;loss=Ldet+10Lmotion. New sweep uses single-thread deterministic training/inference throughout.',
        training_data='Exact V3 240pairs/2455transitions,04/05/11;simulated no-update gaps1/2/4/8. Not natural occlusion data.',
        validation='09/13:56pairs206targets for losses/RMSE;complete636frames for tracking,each trained checkpoint alpha0/alpha1.',
        checkpoint_selection='Per-seed among trained epochs1/2/4/8/12 with alpha1 held fixed;rank full validation IDF1,HOTA,fewerIDSW,earlier epoch. Epoch0 reference only; flag whether trained selection beats epoch0. No alpha/seed tuning.',
        evaluation='Only validation-selected trained epoch per seed,alpha0 and1,complete625frames02/10;freeze all3 choices before evaluation. Do NOT evaluate all epochs on test.',
        controls='Alpha0: same checkpoint detector with motion off. Identical detections within checkpoint on/off. Fresh epoch0 zero-head control in same single-thread runtime, not eligible as a trained selection.',
        exactness='Archived initial4-thread attempt: initialization matched V7 but trained prefixes not bitwise identical; cause unestablished. New single-thread deterministic sweep verified by two3-step replays and a fresh-process first3-step match; save optimizer+RNG. Do not claim exact V7 trained reproduction.',
        train_scenes=base.TRAIN,validation_scenes=base.VALIDATION,evaluation_scenes=base.TEST,
        warm_sha256=digest(base.WARM),inventory_sha256=digest(base.prior.source.OUT/'data_inventory.json'),scaler_sha256=digest(base.prior.source.OUT/'scaler.json'),
        dependency_sha256={str(p.relative_to(HERE.parent)):digest(p) for p in [V7/'network.py',V7/'train.py',V7/'setup.py',HERE.parent/'model.py']},
        scope='Exploratory duration ablation; all scenes inspected previously;constant settings;three seeds;no pristine independent generalization/significance claim.')
    path=OUT/'plan.json'
    if path.exists():assert json.loads(path.read_text())==plan
    else:save(path,plan)
    return plan

def folder(seed):return OUT/'models'/f'seed{seed}'
def checkpoint(seed,epoch):return folder(seed)/f'epoch{epoch:03d}.pt'
def split(phase):
    d=json.loads(base.SPLIT.read_text())
    return {name:d[name] for name in (base.VALIDATION if phase=='validation' else base.TEST)}
if __name__=='__main__':freeze();print(OUT/'plan.json')
