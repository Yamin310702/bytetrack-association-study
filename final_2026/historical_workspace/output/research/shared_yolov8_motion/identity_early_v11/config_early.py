"""Same model/rule/LR; compare early stopping then identity-data diversity."""
from pathlib import Path
import os,sys,json
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent;V10=HERE.parent/'identity_joint_v10'
sys.path.insert(0,str(V10))
import config_id as previous
from unified import Unified,load
sys.path.insert(0,str(HERE))
import torch,numpy as np
OUT=HERE/'results';SEEDS=previous.SEEDS;ARMS=['small_ES','expanded_ES']
MAX_ROUNDS,PATIENCE,MIN_DELTA=6,2,1e-4
IDENTITY_SLOTS=99
POS_WEIGHT=230/95
save,write,digest=previous.save,previous.write,previous.digest
D=previous.D;split=previous.split
GAMMAS={seed:json.loads((V10/'results/selection'/f'{seed}.json').read_text())['gamma'] for seed in SEEDS}

def folder(arm,seed):return OUT/'models'/f'{arm}_s{seed}'
def checkpoint(arm,seed):return folder(arm,seed)/'best.pt'
def freeze():
    value=dict(task='Current identity data+early stopping, then expanded identity data+same early stopping;same model/matching/LR.',
        seeds=SEEDS,arms=ARMS,max_rounds=MAX_ROUNDS,patience=PATIENCE,min_delta=MIN_DELTA,
        selection='Minimum aggregate UNWEIGHTED validation pair BCE among trained rounds1..6;earlier ties. Epoch0 reference only;report whether trained best beats it. Tracking validation is diagnostic,not used to reselect checkpoint.',
        validation='Exact immutable V10 validation26imagepairs/36labelledpairs on09/13. No added validation/evaluation training data.',
        data='small:exact V10 99identityimagepairs325labels;expanded:retain all originals plus<=198new imagepairs from train04/05/11 first-half cached detections. Novel source people first,nearby warm-feature hard negatives,visibility/gap diversity. Observed pairs,not all actual ID switches.',
        budget='Per training round exactly240motion+99identityimage updates for BOTH arms. Small visits all99;expanded rotates shuffled pool without replacement until exhausted. A round is a fixed update budget,not one pass of expanded pool. Report available vs actually seen diversity.',
        supervision='Unchanged motionLdet+10Lmotion;identityLdet+weightedBCE,constant training pos_weight230/95 across arms. Expanded images also affect detection supervision;not an identity-label-only causal claim.',
        architecture='Exact V10 Unified model,16034motion+9569identity head params,shared trainable detector;BN running stats/DFL fixed.',
        optimizer='Exact V10:detector1e-5,motion1e-4,identity1e-3 AdamW,wd1e-4,clip10,single-thread deterministic;no augmentation.',
        matching='Exact V10 tracker/scoring,originalIoUgate,pools/lifecycle;motionalpha1. KEEP previous per-seed gamma fixed,never retune gamma.',
        fixed_gamma={str(k):v for k,v in GAMMAS.items()},
        reference='Reuse old V10 fixed2 trained identity checkpoints/exports at gamma0 and same fixedgamma. Small first2rounds must exactly reproduce V10 full model state.',
        evaluation='After all best-checkpoint hashes frozen,full636trackingvalidation diagnostic and625evaluation02/10;fixed2,smallES,expandedES eachgamma0/fixedgamma. No evaluation epoch/threshold choice.',
        metrics='Safe-allocation TrackEval Identity+independent max-overlap oracle;full identity sequences,no chunk averaging.',
        source_inventory_sha256=digest(V10/'results/data_inventory.json'),source_pair_labels_sha256=digest(V10/'results/pair_labels.csv'),
        source_code_sha256={p.name:digest(p) for p in [V10/'unified.py',V10/'id_tracker.py']},
        old_fixed2_sha256={str(seed):digest(previous.checkpoint('identity',seed)) for seed in SEEDS},
        scope='Exploratory development;all scenes inspected previously;validation very small/correlated. Different selected/stop rounds can mean different total updates;per-round budgets and common-prefix curves reported. No pristine generalization/significance claim.')
    path=OUT/'plan.json'
    if path.exists():assert json.loads(path.read_text())==value
    else:save(path,value)
    return value
if __name__=='__main__':freeze();print(OUT/'plan.json')
