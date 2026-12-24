"""Direct detection and tracking operating-point validation of own trained model."""
from pathlib import Path
import os,sys,json
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent;V11=HERE.parent/'identity_early_v11'
sys.path.insert(0,str(V11))
import config_early as source
sys.path.insert(0,str(HERE))
import torch,numpy as np
BASE=source.previous.prior.prior.base
ROOT,DATA=BASE.ROOT,BASE.DATA
OUT=HERE/'results';SEEDS=source.SEEDS;SIZES=[320,480,640];GAMMAS=source.GAMMAS
save,write,digest=source.save,source.write,source.digest
split=source.split;load=source.load
evaluate=source.previous.prior.evaluate

def checkpoint(seed):return source.checkpoint('expanded_ES',seed)
def freeze():
    plan=dict(task='Improve direct person detection and own learned tracking through controlled inference resolution/scoring operating points.',
        seeds=SEEDS,sizes=SIZES,checkpoints={str(seed):dict(path=str(checkpoint(seed)),sha256=digest(checkpoint(seed))) for seed in SEEDS},
        model='Exact V11 expandedES selected shared YOLOv8n+motion+identity weights;no retraining/architecture change. One shared image forward per frame.',
        detector='TrackNMSfloor.1;separate AP NMSfloor.001,iou.7,max1000,personclass0. Clone raw prediction before each NMS to prevent in-place coordinate conversion coupling.',
        geometry='Actual-size letterbox;all ROI/context boxes normalized to actual input. Existing320-based motion context receives mathematically equivalent virtual320 transform,not global SIZE mutation.',
        tracking='Same own tracker/lifecycle/IoUgates;motionalpha1;identity gamma0 vs oldfixedperseed. No threshold/LR/epoch search.',
        detection_metrics='Custom101-point confidence-greedy person AP50 and meanAP50:.95 with MOT preprocessing,NOT official COCOAP;direct one-to-one cardinality-first precision/recall at score.1;report candidate-existence FN decomposition separately.',
        validation='09/13full636frames:all3sizes,2scoring modes eachseed. Groundtruth only evaluation,never inference.',
        detector_selection='Per seed highest validation customAP50:.95,AP50,recall,smaller size. Global detector checkpoint also selected on validation only.',
        joint_selection='Per seed require detectorAP50:.95 and one-to-one recall >= own320 reference (tiny numeric epsilon);then highest validation HOTA,IDF1,AP50,lower IDSW/TP,smaller size,prefer gamma0 tie. Includes320 fallback.',
        deployment_selection='Single recommended joint seed chosen by validation HOTA,IDF1,AP50,lower IDSW/TP;not test performance. Report all3seed results too.',
        evaluation='After selections hashed:320 reference and perseed selectedjoint settings;detector-selected size AP-only ifdifferent. No evaluation-driven re-selection or whole test grid.',
        scope='Best within tested development operating points,not universal best/SOTA. All scenes previously examined;not pristine generalization. High-res features were not specifically retrained;latency and tradeoffs reported.',
        inference_source_sha256={str(p.relative_to(HERE.parent)):digest(p) for p in [source.V10/'unified.py',source.V10/'id_tracker.py',HERE.parent/'residual_v3/runtime.py',HERE.parent/'residual_v3/contexts.py']})
    path=OUT/'plan.json'
    if path.exists():assert json.loads(path.read_text())==plan
    else:save(path,plan)
    return plan
