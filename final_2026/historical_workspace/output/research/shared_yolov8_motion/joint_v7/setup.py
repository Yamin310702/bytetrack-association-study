"""Isolated joint detection-motion protocol; old experiment outputs read-only."""
from pathlib import Path
import sys,json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'compact_v4'))
import config as prior
from eval_utils import evaluate
sys.path.insert(0,str(HERE))
import torch,numpy as np
OUT=HERE/'results'
SEEDS=[20261201,20261202,20261203]
MAX_EPOCHS,PATIENCE=20,4
ALPHAS=[0.,.25,.5,1.]
ROOT,DATA,SPLIT,WARM=prior.ROOT,prior.DATA,prior.SPLIT,prior.WARM
TRAIN,VALIDATION,TEST=prior.TRAIN,prior.VALIDATION,prior.TEST
save,write,digest=prior.save,prior.write,prior.digest

def freeze():
    value=dict(task='Own shared YOLOv8n + compact temporal motion head, jointly backpropagated detection and motion losses.',
        model='ROI mean previous/current/difference192 + normalized causal KF context18 -> LayerNorm visual192 -> concat210 ->64ReLU->32ReLU->2; delta=.25*tanh; zero output init;16,034 head params.',
        shared='YOLO backbone AND neck trainable, Detect head trainable; fixed DFL integral weights and frozen BatchNorm running statistics only. No detach/cached visual features in training.',
        initialization='Same v2 warm joint epoch6 detector; discard old absolute-motion head. This is further joint fine-tuning, not from scratch.',
        warm_checkpoint_sha256=digest(WARM),train_scenes=TRAIN,validation_scenes=VALIDATION,evaluation_scenes=TEST,
        data_inventory_sha256=digest(prior.source.OUT/'data_inventory.json'),scaler_sha256=digest(prior.source.OUT/'scaler.json'),
        data='Exact v3 images/targets:240train pairs2455transitions,56validation pairs206transitions; own source KF snapshots, simulated no-update gaps1/2/4/8. Not natural occlusion examples. No identity auxiliary loss in this model.',
        inputs='Two images, past observed boxes, causal KF prediction/context. Current GT is a detection/motion target only, never ROI or forward input.',
        loss='Ldet per image +10*(SmoothL1 beta.1(delta,target)+.01mean(delta^2)); same label limitations as prior, no ignore-region detector loss masking.',
        optimizer='AdamW detector1e-5 head1e-4 wd1e-4 clip10; BN stats frozen',
        seeds=SEEDS,max_epochs=MAX_EPOCHS,patience=PATIENCE,min_delta=1e-5,
        epoch_selection='Minimum validation joint objective det+10motion; epoch0 eligible; earlier ties. Save final separately.',
        tracking='Own unchanged KF/lifecycle/Hungarian, learned residual shifts matching box centre only; confirmed>=2past observations,elapsed1..8. Actual KF state/P update preserved.',
        alpha_grid=ALPHAS,tracking_selection='Per-seed full636validationframes09/13; rank IDF1,HOTA,fewerIDSW,smaller alpha. No old-baseline fallback: selection always a v7 model with alpha0..1. Alpha0 is v7 detector without learned motion.',
        evaluation='Full625frames02/10; each seed alpha0,alpha1,validation-selected plus old warm reference. Same detections within each v7 model across alpha; detector differs across models.',
        scope='Exploratory development; all scenes previously inspected; not pristine independent evaluation, no guaranteed improvement or significance claim; first verify architecture/gradient wiring.')
    path=OUT/'plan.json'
    if path.exists():assert json.loads(path.read_text())==value
    else:save(path,value)
    return value
