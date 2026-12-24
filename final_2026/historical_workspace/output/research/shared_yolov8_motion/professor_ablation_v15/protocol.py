"""Matched professor-framework experiment; no identity/matching neural extensions."""
from pathlib import Path
import sys,json,os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
HERE=Path(__file__).resolve().parent;V12=HERE.parent/'resolution_v12';sys.path.insert(0,str(V12))
import config_res as reference
sys.path.insert(0,str(HERE))
import torch,numpy as np
BASE=reference.BASE;V8=reference.source.previous.prior.prior
JointModel,load,D=V8.JointModel,V8.load,V8.D
OUT=HERE/'results';SEEDS=[20261201,20261202,20261203];ARMS=['det_only','frozen_motion','joint'];EPOCHS=3
save,write,digest=reference.save,reference.write,reference.digest
def detector_hash(model):
    import hashlib
    h=hashlib.sha256()
    for k,v in model.detector.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def head_hash(model):
    import hashlib
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        if k.startswith(('visual_norm.','residual_head.')):h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def configure(model,arm):
    model.detector.requires_grad_(arm!='frozen_motion');model.detector.model[-1].dfl.requires_grad_(False)
    for p in model.head_parameters():p.requires_grad_(arm!='det_only')
    return model.train()
def path(arm,seed):return OUT/'models'/f'{arm}_s{seed}'/'final.pt'
def freeze():
    p=dict(task='Professor diagram: shared YOLO backbone/neck + own Motion MLP + unchanged own KF/data association. Matched training-module ablation.',
        arms=ARMS,seeds=SEEDS,epochs=EPOCHS,updates_per_arm=EPOCHS*240,
        initialization='Same prior V2 joint-epoch6 warm detector;new zero-output compact16034param Motion MLP;paired per-seed initial state/order. Warm detector already fine-tuned;not fresh COCO baseline.',
        warm_checkpoint=dict(path=str(BASE.WARM),sha256=digest(BASE.WARM)),
        data='Exact immutable V3 240trainpairs2455targets04/05/11,56valpairs206targets09/13;simulated missed-observation gaps1/2/4/8,not natural occlusion training.',
        inventory_sha256=digest(BASE.prior.source.OUT/'data_inventory.json'),scaler_sha256=digest(BASE.prior.source.OUT/'scaler.json'),
        training_input=320,tracking_input=640,resolution_note='Reuse exact320training caches,all methods inferred640 as previously validated operating point;no per-arm resolution choice.',
        losses={'det_only':'Ldet;Motion MLP frozen and unused','frozen_motion':'10Lmotion;entire detector weights/BN fixed','joint':'Ldet+10Lmotion;backbone/neck/detect+Motion MLP update'},
        motion='delta=.25tanh(MLP),normalized residual around causal KF prediction. Lmotion=SmoothL1_beta.1(delta,target)+.01mean(delta^2). This is not a neural Kalman filter or direct velocity classifier.',
        optimizer='AdamW detector1e-5,motion1e-4,wd1e-4,clip10;single-thread deterministic;BN runningstats and DFL fixed. Same720minibatches/order perarm,not equal FLOPs.',
        selection='Fixed trained epoch3 for all arms/seeds;no epoch/LR/lambda/alpha/seed tuning. Validation losses diagnostic only. Freeze all9 checkpoints before full tracking/evaluation.',
        tracking='Same own F1 IoU/Hungarian/KF/lifecycle:high.6,low.1,highIoU.3,lowIoU.5,gap1;NO identity neural head,OSNet or CE extension. Motionalpha0/1 paired within each checkpoint;det_only alpha0 only.',
        direct_metrics='Custom MOT-preprocessed personAP50/AP50:95,not officialCOCOAP;detectorP/R score.1;TrackEvalHOTA/IDF1/FP/FN/IDs/Frag complete windows;independentIdentityoracle.',
        split=json.loads((reference.OUT/'layout.json').read_text())['splits'],
        scope='Controlled development ablation;all scenes previously inspected;not pristine held-out and not a promise of best model. Current GT only targets/metrics,never motionforward input. KF/Hungarian outside backpropgraph.',
        sources={str(x.relative_to(HERE.parent)):digest(x) for x in [HERE.parent/'joint_v7/network.py',HERE.parent/'residual_v3/residual_model.py',HERE.parent/'residual_v3/runtime.py',HERE.parent/'residual_v3/contexts.py']})
    file=OUT/'plan.json'
    if file.exists():assert json.loads(file.read_text())==p
    else:save(file,p)
    layout=json.loads((reference.OUT/'layout.json').read_text());layout['OUT']=str(OUT);save(OUT/'layout.json',layout)
    return p
