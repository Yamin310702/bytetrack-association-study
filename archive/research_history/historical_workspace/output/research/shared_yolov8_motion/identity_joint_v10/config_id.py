"""Joint identity-target study on real lost-track candidate queries."""
from pathlib import Path
import sys,json,os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent
V9=HERE.parent/'balance_v9';V5=HERE.parent/'association_v5'
sys.path.insert(0,str(V9))
import config_balance as prior
sys.path.insert(0,str(HERE))
import torch,numpy as np
OUT=HERE/'results'
SEEDS=prior.SEEDS;ARMS=['data_control','identity'];EPOCHS=2
GAMMAS=[0.,.05,.1,.2]
D=prior.D
save,write,digest=prior.save,prior.write,prior.digest
split=prior.split

def freeze():
    value=dict(task='Joint detection+motion+identity supervision using real lost-track candidate pairs;data-matched neural control.',
        seeds=SEEDS,arms=ARMS,epochs=EPOCHS,epoch_basis='Fixed2 before this study:prior epoch2 had best mean validation HOTA;first identity-supervision test on small actual-query data.',
        initialization='Same warm V2 detector + zero motion residual; new symmetric identity head zero final layer. Per-seed identical initial states and batch orders across arms.',
        data='Reuse V3 240motion pairs + image pairs reconstructed from all149verified V5 actual rollout groups. Known same/different only;unknown excluded;identity ROI boxes are observed detections,not current GT boxes.',
        target_semantics='Identity same-person label,not recovery eligibility. Already-output source person may still supply valid identity positive. No new late recovery stage or low-score births.',
        architecture='Shared trainable YOLOv8n Backbone/Neck/Detect + own16034param motion head + symmetric identity LayerNorm128+MLP128->64ReLU->16ReLU->1,9569params.',
        training='Motion batches:Ldet+10Lmotion;identity batches:Ldet+BCE(identity),pos_weight=train negative/positive. Data control sees identical batches with identity loss off;no identity gradients. BN stats/DFL fixed.',
        optimizer='AdamW detector1e-5,motion1e-4,identity1e-3;wd1e-4,clip10;single-thread deterministic;no augmentation/early stopping.',
        inference='Fixedmotion alpha1. Identity logits from shared P3 last-observation/current detection descriptors;score=IoU+gamma*tanh(logit) only confirmed lost rows elapsed2..8 with>=2observations. Original IoU gate,stage pools/lifecycle/one-to-one retained.',
        controls='Gamma0 exact original F1+same motion centres on identical detections,verified full windows. No extra recovery pass. Other rows/stages unchanged.',
        validation='09/13 full636frames;per-seed choose identity gamma0/.05/.1/.2 byIDF1,HOTA,fewerIDSW,smaller gamma. Data-control gamma0. All choices fixed before625evaluationframes02/10.',
        evaluation='Data-control gamma0;identity gamma0,raw.1 and selectedgamma. Report all3seeds,not best test seed. No test-gamma selection.',
        metrics='Safe-allocation TrackEval+independent identity-overlap oracle,complete sequences;no chunk averages.',
        warm_sha256=digest(prior.prior.base.WARM),groups_sha256=digest(V5/'results/groups.json'),
        motion_inventory_sha256=digest(prior.prior.base.prior.source.OUT/'data_inventory.json'),
        scope='Development only;all scenes previously examined;real candidate queries not all provenwrongmatches,small anchored-labelled subset. No natural-occlusion generalization/significance guarantee.')
    path=OUT/'plan.json'
    if path.exists():assert json.loads(path.read_text())==value
    else:save(path,value)
    return value

def folder(arm,seed):return OUT/'models'/f'{arm}_s{seed}'
def checkpoint(arm,seed):return folder(arm,seed)/'final.pt'
if __name__=='__main__':freeze();print(OUT/'plan.json')
