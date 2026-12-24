"""Pinned protocol for the first expanded shared-YOLO experiment."""
from pathlib import Path
import csv
import importlib.util
import json
import os
import sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
ROOT = PARENT.parent
sys.path.insert(0, str(PARENT))
from model import SharedMotionModel, DETECTOR
from data import digest, load_pair
import torch
import numpy as np

OUT = Path(os.environ.get('SHARED_YOLO_EXPERIMENT_OUT', str(HERE / 'results'))).resolve()
DATA = Path.home() / 'Downloads/MOT17/train'
SPLIT = ROOT / 'official_controlled_comparison_review/split_info.json'
TRAIN = ['MOT17-04-FRCNN', 'MOT17-05-FRCNN', 'MOT17-11-FRCNN']
VALIDATION = ['MOT17-09-FRCNN', 'MOT17-13-FRCNN']
TEST = ['MOT17-02-FRCNN', 'MOT17-10-FRCNN']
ARMS = ['frozen', 'detector_only', 'joint']
SIZE, EPOCHS, SEED, MOTION_WEIGHT = 320, 6, 20261201, 100.


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('')
        return
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def protocol():
    return dict(train_scenes=TRAIN, validation_scenes=VALIDATION, evaluation_scenes=TEST,
                train_pairs_per_scene=24, validation_pairs_per_scene=12,
                training_period='First half of each training scene only',
                validation_period='First half of each validation scene only',
                evaluation_period='Existing second-half windows, complete 299+326=625 frames',
                gaps=[1, 2, 4, 8], resolution=SIZE, epochs=EPOCHS, seed=SEED,
                arms=ARMS, motion_weight=MOTION_WEIGHT,
                motion_weight_basis='Fixed before expanded validation/evaluation; initial real training-pair audit showed ~1000x detection/motion backbone gradient ratio. Weight100 is a first exploratory balance, not optimal.',
                detector_learning_rate=1e-5, motion_learning_rate=1e-4,
                optimizer='AdamW wd1e-4, global norm clipping10; BatchNorm running stats frozen',
                checkpoint='Fixed final epoch6; no evaluation-based selection or early stopping',
                previous_box_noise='Training only: centre Gaussian std.03 previous wh, log-size Gaussian std.03; same realization per arm. Recompute motion target relative to noisy past box.',
                tracking='Own F1 KF/Hungarian/two-stage + gap1 low recovery + lost-size hold. Replace matching centre only for confirmed tracks with elapsed1..8 and cached last-observation P3. KF x/P update untouched; raw detection output boxes unchanged.',
                systems=['pretrained_KF', 'frozen_MLP', 'detector_only_KF', 'joint_KF', 'joint_MLP'],
                thresholds=dict(high=.6, low=.1, high_iou=.3, low_iou=.5, nms=.7),
                labels='Marked MOT class1 pedestrians for detection. Motion IDs both endpoints visibility>=.3. No special ignore-region loss masking: non-person/distractor boxes are not positive training labels; evaluator applies MOT preprocessing.',
                runtime='Images, past track boxes/last-seen times and cached past features only. No GT inference inputs.',
                scope='Scene-disjoint within this experiment, but all seven scenes examined previously. Exploratory development, single seed; not pristine independent generalization evidence.',
                pretrained_sha256=digest(DETECTOR / 'weights/yolov8n.pt'))


def prepare():
    plan = protocol()
    p = OUT / 'plan.json'
    if p.exists():
        assert json.loads(p.read_text()) == plan, 'Frozen expanded protocol changed'
    else:
        save(p, plan)
    split = json.loads(SPLIT.read_text())
    partitions = {}
    for kind, scenes, count in [('train', TRAIN, 24), ('validation', VALIDATION, 12)]:
        specs = []
        for scene in scenes:
            last = split[scene]['first_original_frame'] - 12
            frames = np.linspace(20, last, count, dtype=int)
            for i, frame in enumerate(frames):
                specs.append(dict(scene=scene, frame=int(frame), gap=[1, 2, 4, 8][i % 4]))
        partitions[kind] = specs
        save(OUT / f'{kind}_manifest.json', specs)
    assert not set(TRAIN) & set(VALIDATION) and not set(TRAIN + VALIDATION) & set(TEST)
    return partitions
