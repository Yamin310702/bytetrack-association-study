"""Whole validation/evaluation windows, GT-free inference and explicit selection."""
import argparse
import csv
import json
import shutil
import settings as s
import contexts
import runtime
from residual_model import ResidualModel
import torch
import numpy as np


def paths(phase):
    return s.OUT / 'tracking' / phase


def scenes(phase):
    split = json.loads(s.SPLIT.read_text())
    return {name: split[name] for name in (s.VALIDATION if phase == 'validation' else s.TEST)}


def name(identity, alpha):
    return 'warm_KF' if identity == 'warm' else f'{identity}_a{round(alpha * 100):03d}'


def infer(phase, identity, model, alphas, checkpoint_sha):
    root = paths(phase)
    marker = root / 'inference' / (identity + '.json')
    if marker.exists():
        return
    model.eval().requires_grad_(False)
    inventory, events, motion_rows = [], [], []
    for scene, info in scenes(phase).items():
        trackers = {alpha: s.create(info['fps']) for alpha in alphas}
        histories = {alpha: {} for alpha in alphas}
        maps, exports = {}, {alpha: [] for alpha in alphas}
        chunks, offsets = [], [0]
        for frame in range(1, info['validation_frames'] + 1):
            original = info['first_original_frame'] + frame - 1
            tensor, transform = s.image_runtime.letterbox(s.DATA / scene / 'img1' / f'{original:06d}.jpg')
            with torch.no_grad():
                raw = model.detector(tensor)
                feature = model.features[0].detach().clone()
                detections = s.image_runtime.detections(raw, transform)
                original_detections = detections.copy()
                for alpha, tracker in trackers.items():
                    centers, audit = runtime.correction_centers(model, tracker, histories[alpha], maps,
                                                                feature, transform, info['fps'], alpha)
                    for f, tid, x, y, r, b, score in tracker.update(detections, centers):
                        exports[alpha].append([f, tid, x, y, r - x, b - y, score, -1, -1, -1])
                    contexts.observe(tracker, detections, histories[alpha])
                    np.testing.assert_array_equal(detections, original_detections)
                    inventory.append(dict(sequence=scene, variant=name(identity, alpha), frame=frame,
                                          original_frame=original, detections=len(detections),
                                          applied_corrections=len(centers)))
                    motion_rows.extend(dict(sequence=scene, variant=name(identity, alpha), **q) for q in audit)
                maps[frame] = feature
                maps = {f: value for f, value in maps.items() if frame - f < 8}
            chunks.append(detections)
            offsets.append(offsets[-1] + len(detections))
            if frame % 150 == 0:
                print(phase, identity, scene, frame, '/', info['validation_frames'], flush=True)
        cache = root / 'detections' / identity / (scene + '.npz')
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, boxes=np.concatenate(chunks), offsets=np.asarray(offsets))
        for alpha, tracker in trackers.items():
            method = name(identity, alpha)
            target = root / 'MOT17/trackers' / method / 'data' / (scene + '.txt')
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('w', newline='') as f:
                csv.writer(f).writerows(exports[alpha])
            if identity == 'warm' and phase == 'evaluation':
                archive = np.loadtxt(s.V2 / 'results/MOT17/trackers/joint_KF/data' / (scene + '.txt'), delimiter=',')
                np.testing.assert_array_equal(np.asarray(exports[alpha]), archive)
            s.save(target.with_suffix('.json'), dict(checkpoint_sha256=checkpoint_sha,
                   detections_sha256=s.digest(cache), prediction_sha256=s.digest(target),
                   alpha=alpha, frame_count=info['validation_frames']))
            events.extend(dict(sequence=scene, variant=method, **q) for q in tracker.events)
    s.write(root / 'inventories' / (identity + '.csv'), inventory)
    s.write(root / 'events' / (identity + '.csv'), events)
    s.write(root / 'corrections' / (identity + '.csv'), motion_rows)
    expected = sum(q['validation_frames'] for q in scenes(phase).values()) * len(alphas)
    assert len(inventory) == expected
    s.save(marker, dict(methods=[name(identity, alpha) for alpha in alphas],
           frames_per_method=expected // len(alphas), checkpoint_sha256=checkpoint_sha,
           same_detections_for_all_alphas=True, current_GT_runtime=False,
           residual_bound=.25, zero_correction_dispatch=True))


def evaluate(phase, identity):
    root = paths(phase)
    target = root / 'evaluations' / identity / 'combined_metrics.csv'
    if target.exists():
        return [metric_types(row) for row in csv.DictReader(target.open())]
    methods = json.loads((root / 'inference' / (identity + '.json')).read_text())['methods']
    loader = s.module('residual_trackeval_loader', s.ROOT / 'stage2_score_experiment/run.py')
    dsclass, metrics = loader.evaluator_modules(s.ROOT / 'custom_opencv_tracker/full_video_study/vendor')
    cfg = dsclass.get_default_dataset_config()
    split = scenes(phase)
    cfg.update(GT_FOLDER=str(s.ROOT / 'detector_pipeline_swap/results/common_gt'),
               TRACKERS_FOLDER=str(root / 'MOT17/trackers'), TRACKERS_TO_EVAL=methods,
               BENCHMARK='MOT17', SPLIT_TO_EVAL='train', SKIP_SPLIT_FOL=True,
               DO_PREPROC=True, PRINT_CONFIG=False,
               SEQ_INFO={n: q['validation_frames'] for n, q in split.items()})
    ds = dsclass(cfg)
    rows, frame_rows, matches = [], [], []
    for method in methods:
        results = {m.get_name(): {} for m in metrics}
        for scene in split:
            raw = ds.get_raw_seq_data(method, scene)
            data = ds.get_preprocessed_seq_data(raw, 'pedestrian')
            hits = {}
            def observer(f, t, g, ov, switched):
                hits.setdefault(int(f), []).append((int(g), int(t), float(ov), bool(switched)))
            metrics[0].observe_match = observer
            for metric in metrics:
                results[metric.get_name()][scene] = metric.eval_sequence(data)
            sums = dict(FP=0, FN=0, IDSW=0)
            for f in range(1, split[scene]['validation_frames'] + 1):
                h = hits.get(f, [])
                row = dict(sequence=scene, variant=method, frame=f,
                           TP=len(h), FP=len(data['tracker_ids'][f - 1]) - len(h),
                           FN=len(data['gt_ids'][f - 1]) - len(h), IDSW=sum(q[3] for q in h))
                frame_rows.append(row)
                for key in sums:
                    sums[key] += row[key]
                matches.extend(dict(sequence=scene, variant=method, frame=f, gt_id=g,
                                    track_id=t, IoU=ov, IDSW=sw) for g, t, ov, sw in h)
            clear = results['CLEAR'][scene]
            for key, native in [('FP', 'CLR_FP'), ('FN', 'CLR_FN'), ('IDSW', 'IDSW')]:
                assert sums[key] == int(clear[native])
        for metric in metrics:
            results[metric.get_name()]['COMBINED_SEQ'] = metric.combine_sequences(results[metric.get_name()])
        for scene in list(split) + ['COMBINED_SEQ']:
            clear, hota, ident = [results[n][scene] for n in ['CLEAR', 'HOTA', 'Identity']]
            rows.append(dict(sequence=scene, variant=method, IDF1=100 * float(ident['IDF1']),
                             HOTA=100 * float(np.mean(hota['HOTA'])), IDSW=int(clear['IDSW']),
                             FP=int(clear['CLR_FP']), FN=int(clear['CLR_FN']), Frag=int(clear['Frag']),
                             IDTP=int(ident['IDTP']), IDFP=int(ident['IDFP']), IDFN=int(ident['IDFN'])))
    combined = [q for q in rows if q['sequence'] == 'COMBINED_SEQ']
    s.write(target.parent / 'metrics.csv', rows)
    s.write(target, combined)
    s.write(target.parent / 'frame_audit.csv', frame_rows)
    s.write(target.parent / 'CLEAR_matches.csv', matches)
    return combined


def metric_types(row):
    return {k: (float(v) if k in ['IDF1', 'HOTA'] else int(v)
                if k in ['IDSW', 'FP', 'FN', 'Frag', 'IDTP', 'IDFP', 'IDFN'] else v)
            for k, v in row.items()}


def canonical_selection(value):
    if isinstance(value, list):
        return [canonical_selection(v) for v in value]
    if isinstance(value, dict):
        return {k: metric_types(v) if k == 'metrics' else canonical_selection(v) for k, v in value.items()}
    return value


def select(arm, seed, validation):
    identity = f'{arm}_s{seed}'
    target = s.OUT / 'selection' / (identity + '.json')
    warm = evaluate('validation', 'warm')[0]
    candidates = [dict(source='warm_baseline', alpha=0., method='warm_KF', metrics=warm)]
    for row in validation:
        alpha = int(row['variant'].split('_a')[-1]) / 100
        candidates.append(dict(source='checkpoint', alpha=alpha, method=row['variant'], metrics=row))
    def rank(q):
        r = q['metrics']
        return float(r['IDF1']), float(r['HOTA']), -int(r['IDSW']), q['source'] == 'warm_baseline', -q['alpha']
    chosen = max(candidates, key=rank)
    summary = json.loads((s.OUT / 'models' / identity / 'summary.json').read_text())
    result = dict(arm=arm, seed=seed, selected=chosen,
                  selected_epoch=summary['selected_epoch'], best_checkpoint_sha256=summary['best_sha256'],
                  residual_active=chosen['source'] == 'checkpoint' and chosen['alpha'] > 0 and summary['selected_epoch'] > 0,
                  selection_data='Only validation09/13, full636frames; no evaluation02/10 score',
                  candidates=candidates)
    if target.exists():
        assert canonical_selection(json.loads(target.read_text())) == canonical_selection(result)
    else:
        s.save(target, result)
    print(identity, 'VALIDATION SELECTED', chosen['source'], chosen['alpha'], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['validation', 'evaluation'], required=True)
    parser.add_argument('--arm', choices=s.ARMS)
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    s.freeze()
    torch.set_num_threads(4)
    warm = ResidualModel()
    infer(args.phase, 'warm', warm, [0.], s.digest(s.WARM))
    evaluate(args.phase, 'warm')
    for arm in ([args.arm] if args.arm else s.ARMS):
        for seed in ([args.seed] if args.seed else s.SEEDS):
            identity = f'{arm}_s{seed}'
            folder = s.OUT / 'models' / identity
            assert (folder / 'summary.json').exists(), f'{identity} training not complete'
            model = ResidualModel()
            checkpoint = folder / 'best.pt'
            model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=False)['state_dict'])
            if args.phase == 'validation':
                alphas = s.ALPHAS
            else:
                chosen = json.loads((s.OUT / 'selection' / (identity + '.json')).read_text())['selected']
                alphas = sorted({0., 1., chosen['alpha']})
            infer(args.phase, identity, model, alphas, s.digest(checkpoint))
            combined = evaluate(args.phase, identity)
            if args.phase == 'validation':
                select(arm, seed, combined)
            for row in combined:
                print(args.phase, row, flush=True)


if __name__ == '__main__':
    main()
