"""One frozen YOLO pass per image for all heads and calibration settings."""
import argparse
import json
import csv
import config as c
from small_model import load_head
from eval_utils import evaluate, typed
import torch
import numpy as np


def method(identity, alpha):
    return f'{identity}_a{round(alpha * 100):03d}'


def select(rows):
    lookup = {r['variant']: r for r in rows}
    baseline = lookup['KF_reference']
    for arm in c.ARMS:
        for seed in c.SEEDS:
            identity = f'{arm}_s{seed}'
            summary = json.loads((c.OUT / 'models' / identity / 'summary.json').read_text())
            candidates = [dict(alpha=0., method='KF_reference', metrics=baseline)]
            candidates += [dict(alpha=a, method=method(identity, a), metrics=lookup[method(identity, a)]) for a in c.ALPHAS if a > 0]
            def rank(q):
                r = q['metrics']
                return r['IDF1'], r['HOTA'], -r['IDSW'], -q['alpha']
            chosen = max(candidates, key=rank)
            value = dict(arm=arm, seed=seed, selected=chosen, selected_epoch=summary['selected_epoch'],
                         residual_active=chosen['alpha'] > 0 and summary['selected_epoch'] > 0,
                         checkpoint_sha256=summary['best_sha256'],
                         selection_data='Full validation09/13 only,636frames; no evaluation metric', candidates=candidates)
            path = c.OUT / 'selection' / (identity + '.json')
            if path.exists():
                assert json.loads(path.read_text()) == value
            else:
                c.save(path, value)
            print(identity, 'SELECTED alpha', chosen['alpha'], 'epoch', summary['selected_epoch'], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['validation', 'evaluation'], required=True)
    args = parser.parse_args()
    c.freeze()
    torch.set_num_threads(4)
    root = c.OUT / 'tracking' / args.phase
    split_all = json.loads(c.SPLIT.read_text())
    split = {name: split_all[name] for name in (c.VALIDATION if args.phase == 'validation' else c.TEST)}
    models, choices, specs = {}, {}, [('KF_reference', None, 0.)]
    selection_hashes = {}
    for arm in c.ARMS:
        for seed in c.SEEDS:
            identity = f'{arm}_s{seed}'
            folder = c.OUT / 'models' / identity
            assert (folder / 'summary.json').exists(), identity + ' training not complete'
            model, metadata = load_head(folder / 'best.pt')
            models[identity] = model.eval().requires_grad_(False)
            if args.phase == 'validation':
                alphas = c.ALPHAS[1:]
            else:
                selection_path = c.OUT / 'selection' / (identity + '.json')
                chosen = json.loads(selection_path.read_text())['selected']
                selection_hashes[identity] = c.digest(selection_path)
                alphas = sorted({1., chosen['alpha']} - {0.})
            specs.extend((method(identity, a), identity, a) for a in alphas)
    marker = root / 'inference_checks.json'
    if not marker.exists():
        encoder = c.LargeResidual().eval().requires_grad_(False)
        inventory, caches = [], []
        for scene, info in split.items():
            trackers = {name: c.source.create(info['fps']) for name, _, _ in specs}
            histories = {name: {} for name, _, _ in specs}
            exports = {name: [] for name, _, _ in specs}
            maps, chunks, offsets = {}, [], [0]
            for frame in range(1, info['validation_frames'] + 1):
                original = info['first_original_frame'] + frame - 1
                tensor, tr = c.source.image_runtime.letterbox(c.DATA / scene / 'img1' / f'{original:06d}.jpg')
                with torch.no_grad():
                    raw = encoder.detector(tensor)
                    feature = encoder.features[0].detach().clone()
                    boxes = c.source.image_runtime.detections(raw, tr)
                    frozen_boxes = boxes.copy()
                    for name, identity, alpha in specs:
                        tracker = trackers[name]
                        centers, audit = ({}, []) if alpha == 0 else c.residual_runtime.correction_centers(
                            models[identity], tracker, histories[name], maps, feature, tr, info['fps'], alpha)
                        output = tracker.update(boxes, centers)
                        for f, tid, x, y, r, b, score in output:
                            exports[name].append([f, tid, x, y, r - x, b - y, score, -1, -1, -1])
                        c.contexts.observe(tracker, boxes, histories[name])
                        np.testing.assert_array_equal(boxes, frozen_boxes)
                        values = [q['correction_pixels'] for q in audit]
                        inventory.append(dict(sequence=scene, variant=name, frame=frame,
                                original_frame=original, outputs=len(output), corrections=len(centers),
                                correction_mean_pixels=float(np.mean(values)) if values else 0.,
                                correction_max_pixels=float(max(values)) if values else 0.))
                    maps[frame] = feature
                    maps = {f: value for f, value in maps.items() if frame - f < 8}
                chunks.append(boxes)
                offsets.append(offsets[-1] + len(boxes))
                if frame % 100 == 0:
                    print(args.phase, scene, frame, '/', info['validation_frames'], len(specs), 'systems', flush=True)
            cache = root / 'detections' / (scene + '.npz')
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, boxes=np.concatenate(chunks), offsets=np.asarray(offsets))
            caches.append(dict(sequence=scene, sha256=c.digest(cache), detections=offsets[-1]))
            for name, identity, alpha in specs:
                target = root / 'MOT17/trackers' / name / 'data' / (scene + '.txt')
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('w', newline='') as f:
                    csv.writer(f).writerows(exports[name])
                if identity is None:
                    archive = np.loadtxt(c.V3 / 'results/tracking' / args.phase / 'MOT17/trackers/warm_KF/data' / (scene + '.txt'), delimiter=',')
                    np.testing.assert_array_equal(np.asarray(exports[name]), archive)
                c.save(target.with_suffix('.json'), dict(prediction_sha256=c.digest(target),
                       detector_checkpoint_sha256=c.digest(c.WARM), detections_sha256=c.digest(cache),
                       residual_checkpoint_sha256=c.digest(c.OUT / 'models' / identity / 'best.pt') if identity else None,
                       alpha=alpha, selection_sha256=selection_hashes.get(identity)))
        c.write(root / 'frame_inventory.csv', inventory)
        c.save(root / 'detection_caches.json', caches)
        count = sum(q['validation_frames'] for q in split.values())
        assert len(inventory) == count * len(specs)
        c.save(marker, dict(methods=[q[0] for q in specs], frames_per_method=count,
               shared_single_frozen_encoder=True, same_detections_all_methods=True,
               original_baseline_exports_exact=True, current_GT_inference=False,
               selection_sha256=selection_hashes, residual_bound=.25))
    else:
        assert json.loads(marker.read_text())['methods'] == [q[0] for q in specs]
    rows = evaluate(root, split, [q[0] for q in specs])
    if args.phase == 'validation':
        select(rows)


if __name__ == '__main__':
    main()
