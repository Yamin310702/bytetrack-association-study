"""Matched-scope heuristic controls and validation-selected neural late recovery."""
import argparse
import csv
import json
import protocol as p
from tracker import Tracker
from network import AssociationNet
import features
import torch
import numpy as np


def hname(bias):
    return f'IoU_b{round(bias * 1000):03d}'


def nname(identity, bias):
    return f'{identity}_b{round(bias * 1000):03d}'


def rank(candidate):
    row = candidate['metrics']
    priority = {'F1': 2, 'heuristic': 1, 'neural': 0}[candidate['kind']]
    return row['IDF1'], row['HOTA'], -row['IDSW'], priority, candidate['bias']


def selection(rows):
    lookup = {r['variant']: r for r in rows}
    controls = [dict(method='F1_reference', kind='F1', bias=0., metrics=lookup['F1_reference'])]
    controls += [dict(method=hname(b), kind='heuristic', bias=b, metrics=lookup[hname(b)]) for b in p.BIASES]
    best_control = max(controls, key=rank)
    target = p.OUT / 'selection/heuristic.json'
    if target.exists():
        assert json.loads(target.read_text()) == best_control
    else:
        p.save(target, best_control)
    for arm in p.ARMS:
        for seed in p.SEEDS:
            identity = f'{arm}_s{seed}'
            summary = json.loads((p.OUT / 'models' / identity / 'summary.json').read_text())
            candidates = controls + [dict(method=nname(identity, b), kind='neural', bias=b,
                                         metrics=lookup[nname(identity, b)]) for b in p.BIASES]
            chosen = max(candidates, key=rank)
            value = dict(arm=arm, seed=seed, selected=chosen, selected_epoch=summary['selected_epoch'],
                         neural_active=chosen['kind'] == 'neural' and summary['selected_epoch'] > 0,
                         best_sha256=summary['best_sha256'], selection_data='Validation09/13 only,636frames',
                         candidates=candidates)
            path = p.OUT / 'selection' / (identity + '.json')
            if path.exists():
                assert json.loads(path.read_text()) == value
            else:
                p.save(path, value)
            print(identity, 'SELECTED', chosen['kind'], chosen['bias'], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['validation', 'evaluation'], required=True)
    args = parser.parse_args()
    p.freeze()
    torch.set_num_threads(4)
    root = p.OUT / 'tracking' / args.phase
    split_all = json.loads(p.SPLIT.read_text())
    split = {s: split_all[s] for s in (p.VALIDATION if args.phase == 'validation' else p.TEST)}
    specs = {'F1_reference': dict(mode='off', scorer=None, bias=0.)}
    if args.phase == 'validation':
        for b in p.BIASES:
            specs[hname(b)] = dict(mode='heuristic', scorer=None, bias=b)
    else:
        best = json.loads((p.OUT / 'selection/heuristic.json').read_text())
        for b in sorted({0., best['bias']}):
            if best['kind'] != 'F1' or b == 0:
                specs[hname(b)] = dict(mode='heuristic', scorer=None, bias=b)
    selection_hashes = {}
    for arm in p.ARMS:
        for seed in p.SEEDS:
            identity = f'{arm}_s{seed}'
            folder = p.OUT / 'models' / identity
            assert (folder / 'summary.json').exists()
            saved = torch.load(folder / 'best.pt', map_location='cpu', weights_only=False)
            assert saved['detector_sha256'] == p.digest(p.WARM)
            model = AssociationNet(arm)
            model.load_state_dict(saved['state_dict'], strict=True)
            scorer = model.scorer()
            if args.phase == 'validation':
                biases = p.BIASES
            else:
                path = p.OUT / 'selection' / (identity + '.json')
                choice = json.loads(path.read_text())['selected']
                selection_hashes[identity] = p.digest(path)
                biases = sorted({0., choice['bias']} if choice['kind'] == 'neural' else {0.})
            for b in biases:
                specs[nname(identity, b)] = dict(mode='neural', scorer=scorer, bias=b)
    marker = root / 'inference_checks.json'
    if not marker.exists():
        encoder = p.prior.LargeResidual().eval().requires_grad_(False)
        inventory, event_rows, extra_rows, cache_rows = [], [], [], []
        for scene, info in split.items():
            trackers = {name: Tracker(info['fps'], **spec) for name, spec in specs.items()}
            boxes_cache, vectors_cache, offsets = [], [], [0]
            for frame in range(1, info['validation_frames'] + 1):
                original = info['first_original_frame'] + frame - 1
                tensor, transform = p.prior.source.image_runtime.letterbox(p.DATA / scene / 'img1' / f'{original:06d}.jpg')
                with torch.no_grad():
                    raw = encoder.detector(tensor)
                    boxes = p.prior.source.image_runtime.detections(raw, transform)
                    vectors = features.descriptors(encoder.features[0], boxes, transform)
                original_boxes = boxes.copy()
                for name, tracker in trackers.items():
                    before = len(tracker.extra_events)
                    output = tracker.update(boxes, vectors)
                    np.testing.assert_array_equal(boxes, original_boxes)
                    rows = getattr(tracker, 'export_rows', None)
                    if rows is None:
                        tracker.export_rows = []
                    for f, tid, x, y, r, b, score in output:
                        tracker.export_rows.append([f, tid, x, y, r - x, b - y, score, -1, -1, -1])
                    inventory.append(dict(sequence=scene, variant=name, frame=frame, outputs=len(output),
                                           extra_matches=len(tracker.extra_events) - before))
                boxes_cache.append(boxes); vectors_cache.append(vectors); offsets.append(offsets[-1] + len(boxes))
                if frame % 150 == 0:
                    print(args.phase, scene, frame, '/', info['validation_frames'], len(specs), 'systems', flush=True)
            cache = root / 'detections' / (scene + '.npz')
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, boxes=np.concatenate(boxes_cache), vectors=np.concatenate(vectors_cache), offsets=np.asarray(offsets))
            cache_rows.append(dict(sequence=scene, frames=frame, detections=offsets[-1], sha256=p.digest(cache)))
            for name, tracker in trackers.items():
                target = root / 'MOT17/trackers' / name / 'data' / (scene + '.txt')
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('w', newline='') as f:
                    csv.writer(f).writerows(tracker.export_rows)
                if name == 'F1_reference':
                    reference = np.loadtxt(p.prior.V3 / 'results/tracking' / args.phase / 'MOT17/trackers/warm_KF/data' / (scene + '.txt'), delimiter=',')
                    np.testing.assert_array_equal(np.asarray(tracker.export_rows), reference)
                p.save(target.with_suffix('.json'), dict(prediction_sha256=p.digest(target),
                       detections_sha256=p.digest(cache), detector_sha256=p.digest(p.WARM),
                       mode=specs[name]['mode'], bias=specs[name]['bias']))
                event_rows.extend(dict(sequence=scene, variant=name, **q) for q in tracker.events)
                extra_rows.extend(dict(sequence=scene, variant=name, **q) for q in tracker.extra_events)
        p.write(root / 'frame_inventory.csv', inventory)
        p.write(root / 'events.csv', event_rows)
        p.write(root / 'extra_matches.csv', extra_rows)
        p.write(root / 'cache_inventory.csv', cache_rows)
        count = sum(q['validation_frames'] for q in split.values())
        assert len(inventory) == count * len(specs)
        p.save(marker, dict(methods=list(specs), frames_per_method=count, same_detections_all_methods=True,
               frozen_encoder=True, original_F1_exports_exact=True, no_GT_runtime=True,
               selection_sha256=selection_hashes, descriptor='Past last-observation64D P3, no future/GT template'))
    else:
        assert json.loads(marker.read_text())['methods'] == list(specs)
    rows = p.evaluate(root, split, list(specs))
    if args.phase == 'validation':
        selection(rows)


if __name__ == '__main__':
    main()
