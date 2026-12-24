"""Prospective residual experiment, preserving all v2 results."""
from pathlib import Path
import os
import sys
import json

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
V2 = PARENT / 'experiment_v2'
sys.path.insert(0, str(V2))
import common as prior
import inference as image_runtime
from tracker_adapter import create, BaseTracker, Config
from assignment import iou_matrix
sys.path.insert(0, str(HERE))
import numpy as np
import torch

ROOT, DATA, SPLIT = prior.ROOT, prior.DATA, prior.SPLIT
TRAIN, VALIDATION, TEST = prior.TRAIN, prior.VALIDATION, prior.TEST
OUT = Path(os.environ.get('RESIDUAL_EXPERIMENT_OUT', str(HERE / 'results'))).resolve()
WARM = V2 / 'results/models/joint/final.pt'
SIZE, EPOCHS = 320, 12
SEEDS = [20261201, 20261202, 20261203]
ARMS = ['frozen_residual', 'shared_residual']
ALPHAS = [0., .25, .5, 1.]
save, write, digest, module = prior.save, prior.write, prior.digest, prior.module
NAMES = ['cx', 'cy', 'w', 'h', 'KF_dx_w', 'KF_dy_h', 'KF_vx_w', 'KF_vy_h',
         'pred_sigma_x_w', 'pred_sigma_y_h', 'log_KF_w_ratio', 'log_KF_h_ratio',
         'elapsed_seconds', 'elapsed_over8', 'last_score', 'log_observation_count',
         'observed_vx_w', 'observed_vy_h']


def protocol():
    return dict(train_scenes=TRAIN, validation_scenes=VALIDATION, evaluation_scenes=TEST,
                train_anchors_per_scene=20, validation_anchors_per_scene=8,
                gaps=[1, 2, 4, 8], requested_train_pairs=240, requested_validation_pairs=64,
                seed_values=SEEDS, arms=ARMS, max_epochs=EPOCHS, resolution=SIZE,
                initialization='V2 joint detector epoch6. Discard old absolute motion head; new residual head output layer exactly zero.',
                warm_checkpoint_sha256=digest(WARM),
                context_features=NAMES, output='delta=.25*tanh(MLP), last-observation box-size units',
                motion_input='Previous P3 sampled around source detection, current P3 sampled around KF prediction with uncertainty-expanded search. No current GT ROI.',
                collection='GT-free F1 rollout on warm detector first halves, then offline unique-source-GT supervision with consistent last2 observation owners. Copy real source KF snapshot and predict without updates for1/2/4/8 frames; simulated observation gaps, not natural occlusion counts.',
                labels='Marked positive-size person GT, source/current visibility>=.3. Training GT only targets/label audit and detection loss. No special ignore-region training-loss masking.',
                model='LN1728 visual features + train-only normalized18 context ->128ReLU->64ReLU->2; zero final layer; additive centre correction only',
                loss='Ldet per image +10*(SmoothL1 beta.1 residual error +.01*mean(delta^2)); targets not clipped',
                optimizer='AdamW detector1e-5 residual1e-4 wd1e-4 clip10; BN stats frozen; frozen arm caches initial visual features',
                epoch_selection='Validation residual loss, epoch0 eligible; prefer earlier epoch on ties. Save final separately.',
                alpha_grid=ALPHAS,
                tracking_selection='Full validation windows09/13: IDF1, HOTA, fewerIDSW, prefer smaller alpha ties. Eligible warm KF fallback. Per seed/arm, never evaluation-based selection.',
                inference='Same own F1 tracker. KF mean/covariance update untouched; residual shifts matching centre only for confirmed >=2 observations, elapsed1..8. Zero outputs dispatch unchanged baseline.',
                evaluation='Full same625frames02/10, matched checkpoint-KF vs alpha1 vs validation-selected; all scenes previously inspected. Exploratory, not pristine independent validation.',
                improvement_claim='Report per-seed metrics, mean deltas and tradeoffs; zero/fallback is not neural improvement. No significance claim from3seeds.')


def freeze():
    plan = protocol()
    path = OUT / 'plan.json'
    if path.exists():
        assert json.loads(path.read_text()) == plan, 'Residual protocol changed'
    else:
        save(path, plan)
    return plan
