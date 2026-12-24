"""Frozen-detector compact residual ablation; old studies are read-only inputs."""
from pathlib import Path
import sys
import os
import json

HERE = Path(__file__).resolve().parent
V3 = HERE.parent / 'residual_v3'
sys.path.insert(0, str(V3))
import settings as source
import dataset as source_data
import contexts
import runtime as residual_runtime
from residual_model import ResidualModel as LargeResidual
sys.path.insert(0, str(HERE))
import numpy as np
import torch

OUT = Path(os.environ.get('COMPACT_RESIDUAL_OUT', str(HERE / 'results'))).resolve()
ROOT, DATA, SPLIT, WARM = source.ROOT, source.DATA, source.SPLIT, source.WARM
TRAIN, VALIDATION, TEST = source.TRAIN, source.VALIDATION, source.TEST
SEEDS = [20261201, 20261202, 20261203]
ARMS = ['context_only', 'compact_visual']
ALPHAS = [0., .25, .5, 1.]
MAX_EPOCHS, PATIENCE, MIN_DELTA = 30, 5, 1e-6
save, write, digest, module = source.save, source.write, source.digest, source.module


def protocol():
    return dict(arms=ARMS, seeds=SEEDS, detector='Same frozen v2 joint YOLOv8n epoch6,320x320',
                detector_sha256=digest(WARM), source_inventory_sha256=digest(V3 / 'results/data_inventory.json'),
                source_scaler_sha256=digest(V3 / 'results/scaler.json'),
                train_scenes=TRAIN, validation_scenes=VALIDATION, evaluation_scenes=TEST,
                data='Reuse exact v3 240train pairs/2455transitions and56validation pairs/206transitions. Simulated no-update gaps from real KF snapshots, not new real occlusion data.',
                context_only='18->32ReLU->16ReLU->2;1170parameters; no visual inputs',
                compact_visual='Mean pool3x3 regions to64channels for each of old/current/difference=192;LayerNorm192+context18->32ReLU->16ReLU->2;7698parameters',
                initialization='Final linear weights/bias zero. Outputdelta=.25*tanh. Exact zero dispatch.',
                loss='10*(SmoothL1 beta.1 +.01*mean(delta^2)), same residual targets asv3; no detector updates.',
                optimizer='AdamW lr1e-4 wd1e-4 clip10; same hidden widths; difference in visual input also changes parameter count.',
                max_epochs=MAX_EPOCHS, patience=PATIENCE, min_delta=MIN_DELTA,
                epoch_selection='Validation residual loss, epoch0 eligible, earlier ties; stop after5 consecutive epochs without improvement>1e-6. Save best and final.',
                tracking_selection='Full636validation frames09/13. Alpha0,.25,.5,1;IDF1,HOTA,fewerIDSW,preferbaseline/smalleralpha ties. Freeze per-seed choice before evaluation.',
                evaluation='Same625frames02/10. Baseline, rawalpha1 and selected alpha only; no evaluation tuning. Same detections across all heads and alphas.',
                tracking='Unchanged own F1 KF/Hungarian/gap1 low recovery/lost-size hold; eligible>=2past observations,elapsed1..8; matching-centre residual only.',
                inference='No GT/scene IDs/future input. Context-only ignores all visual vectors. Compact model uses current/previous YOLO features, always frozen.',
                scope='All scenes previously inspected. Exploratory capacity/input ablation,3seeds; no independent generalization/significance claim.')


def freeze():
    value = protocol()
    path = OUT / 'plan.json'
    if path.exists():
        assert json.loads(path.read_text()) == value, 'Compact protocol changed'
    else:
        save(path, value)
    return value


def read_csv(path):
    import csv
    return list(csv.DictReader(path.open()))
