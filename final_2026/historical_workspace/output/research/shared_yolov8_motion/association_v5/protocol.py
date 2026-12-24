"""Actual lost-track association/no-match experiment, with frozen YOLO controls."""
from pathlib import Path
import sys
import os
import json
import csv

HERE = Path(__file__).resolve().parent
V4 = HERE.parent / 'compact_v4'
sys.path.insert(0, str(V4))
import config as prior
from eval_utils import evaluate, typed
sys.path.insert(0, str(HERE))
import numpy as np
import torch

OUT = Path(os.environ.get('ASSOCIATION_EXPERIMENT_OUT', str(HERE / 'results'))).resolve()
ROOT, DATA, SPLIT, WARM = prior.ROOT, prior.DATA, prior.SPLIT, prior.WARM
TRAIN, VALIDATION, TEST = prior.TRAIN, prior.VALIDATION, prior.TEST
SEEDS, ARMS = [20261201, 20261202, 20261203], ['geometry', 'visual_pair']
BIASES = [0., .05, .1, .2]
MAX_EPOCHS, PATIENCE = 100, 12
save, write, digest, module = prior.save, prior.write, prior.digest, prior.module
PAIR_NAMES = ['IoU', 'dx_w', 'dy_h', 'log_w_ratio', 'log_h_ratio', 'distance', 'det_score',
              'gap_seconds', 'sigma_x_w', 'sigma_y_h', 'source_score', 'row_IoU_margin',
              'column_IoU_margin', 'log_candidate_count', 'gap_over8']
QUERY_NAMES = ['gap_seconds', 'source_score', 'log_candidate_count', 'max_IoU',
               'top_IoU_margin', 'sigma_x_w', 'sigma_y_h', 'observed_speed']


def read(path):
    return list(csv.DictReader(path.open()))


def freeze():
    plan = dict(train_scenes=TRAIN, validation_scenes=VALIDATION, evaluation_scenes=TEST,
        detector='Same frozen warm YOLOv8n320, no OSNet', detector_sha256=digest(WARM),
        collection='Full first-half actual F1 and IoU-extra rollouts; no simulated dropouts. Collect before extra pass/birth, after existing confirmed/low/recovery/tentative stages. Two causal policies; deduplicate identical retained inputs.',
        pool='Previously lost confirmed tracks, >=2past observations, elapsed2..8, unmatched after original stages. Unused detections>=.1; distance<=2 in last-box units; size ratios[.25,4]. No current GT inference inputs.',
        gallery='Last observed detection P3 mean64 L2 descriptor, updated on actual matches/births only; no future/GT templates.',
        labels='Offline only: source last2 observation boxes uniquely map to same valid marked GT, no ignored overlap>=.5. Candidate unique valid GT=>same1/other0; ambiguous/ignore/unmatched unknown-1. No-match only all candidates known other people. Source-current absence alone never labels background negative.',
        loss='Masked listwise logsumexp, unknown candidate logits excluded; positives may be partial. Verified no-match groups fully labelled. Equal training mass positive/no-match; validation unweighted.',
        pair_features=PAIR_NAMES, query_features=QUERY_NAMES,
        geometry='15->32ReLU->16ReLU->1 residual; query8->16ReLU->1 no-match;1218params',
        visual_pair='Shared64->16 normalized projection;absdiff16+product16+pair15->32ReLU->16ReLU->1;query head;3282params',
        prior='candidate logit=IoU-.1+pair_residual; none_logit=query_residual; compare difference minus bias. Own Hungarian with zero-cost unmatched dummy columns. Zero heads exactly IoU-extra.',
        optimizer='AdamW lr.001 wd.001,batch16groups,clip5;train-only scalar normalizer stdfloor.05 clip10',
        max_epochs=MAX_EPOCHS, patience=PATIENCE, min_delta=1e-5, seeds=SEEDS, arms=ARMS,
        epoch_selection='Validation group loss, epoch0 heuristic eligible; earlier ties. No evaluation-based checkpoint selection.',
        biases=BIASES, controls='F1, IoU-extra at all4biases. Compare learned head to validation-selected tuned heuristic, not only original F1.',
        tracking_selection='Full validation636frames09/13, IDF1,HOTA,fewerIDSW,preferF1 thenheuristic ties thenhigherbias. Each NN pipeline can fall back.',
        evaluation='Same complete625frames02/10;F1,priorbias0,selectedheuristic,NNrawbias0 and selected configs. Preserve full identity sequences; no chunk averaging.',
        scope='All scenes previously examined; exploratory development3seeds, no independent generalization/significance claim. Extra pass scope is a separate control from neural learning.')
    path = OUT / 'plan.json'
    if path.exists():
        assert json.loads(path.read_text()) == plan
    else:
        save(path, plan)
    return plan
