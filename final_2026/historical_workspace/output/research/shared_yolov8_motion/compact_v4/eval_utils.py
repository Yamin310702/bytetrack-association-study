"""Pinned full-window tracking metrics; never average frame-chunk IDF1/HOTA."""
import json
import csv
import config as c
import numpy as np


def typed(row):
    return {k: float(v) if k in ['IDF1', 'HOTA'] else int(v)
            if k in ['IDSW', 'FP', 'FN', 'Frag', 'IDTP', 'IDFP', 'IDFN'] else v for k, v in row.items()}


def evaluate(root, split, methods):
    combined_path = root / 'combined_metrics.csv'
    if combined_path.exists():
        result = [typed(r) for r in c.read_csv(combined_path)]
        assert {r['variant'] for r in result} == set(methods)
        return result
    loader = c.module('small_residual_trackeval_loader', c.ROOT / 'stage2_score_experiment/run.py')
    dataset_class, metrics = loader.evaluator_modules(c.ROOT / 'custom_opencv_tracker/full_video_study/vendor')
    cfg = dataset_class.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(c.ROOT / 'detector_pipeline_swap/results/common_gt'),
               TRACKERS_FOLDER=str(root / 'MOT17/trackers'), TRACKERS_TO_EVAL=methods,
               BENCHMARK='MOT17', SPLIT_TO_EVAL='train', SKIP_SPLIT_FOL=True,
               DO_PREPROC=True, PRINT_CONFIG=False,
               SEQ_INFO={s: q['validation_frames'] for s, q in split.items()})
    dataset = dataset_class(cfg)
    rows, frames, matches = [], [], []
    for method in methods:
        results = {m.get_name(): {} for m in metrics}
        for scene in split:
            path = root / 'MOT17/trackers' / method / 'data' / (scene + '.txt')
            metadata = json.loads(path.with_suffix('.json').read_text())
            assert c.digest(path) == metadata['prediction_sha256']
            data = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(method, scene), 'pedestrian')
            hits = {}
            def observe(f, t, g, ov, switched):
                hits.setdefault(int(f), []).append((int(t), int(g), float(ov), bool(switched)))
            metrics[0].observe_match = observe
            for metric in metrics:
                results[metric.get_name()][scene] = metric.eval_sequence(data)
            totals = dict(FP=0, FN=0, IDSW=0)
            for f in range(1, split[scene]['validation_frames'] + 1):
                h = hits.get(f, [])
                q = dict(sequence=scene, variant=method, frame=f, TP=len(h),
                         FP=len(data['tracker_ids'][f - 1]) - len(h),
                         FN=len(data['gt_ids'][f - 1]) - len(h), IDSW=sum(v[3] for v in h))
                frames.append(q)
                for k in totals:
                    totals[k] += q[k]
                matches.extend(dict(sequence=scene, variant=method, frame=f, track_id=t,
                                    gt_id=g, IoU=ov, IDSW=sw) for t, g, ov, sw in h)
            clear = results['CLEAR'][scene]
            for key, native in [('FP', 'CLR_FP'), ('FN', 'CLR_FN'), ('IDSW', 'IDSW')]:
                assert totals[key] == int(clear[native])
        for metric in metrics:
            results[metric.get_name()]['COMBINED_SEQ'] = metric.combine_sequences(results[metric.get_name()])
        for scene in list(split) + ['COMBINED_SEQ']:
            clear, hota, ident = [results[name][scene] for name in ['CLEAR', 'HOTA', 'Identity']]
            rows.append(dict(sequence=scene, variant=method, IDF1=100 * float(ident['IDF1']),
                  HOTA=100 * float(np.mean(hota['HOTA'])), IDSW=int(clear['IDSW']),
                  FP=int(clear['CLR_FP']), FN=int(clear['CLR_FN']), Frag=int(clear['Frag']),
                  IDTP=int(ident['IDTP']), IDFP=int(ident['IDFP']), IDFN=int(ident['IDFN'])))
        print(root.name, rows[-1], flush=True)
    combined = [r for r in rows if r['sequence'] == 'COMBINED_SEQ']
    c.write(root / 'metrics.csv', rows)
    c.write(combined_path, combined)
    c.write(root / 'frame_audit.csv', frames)
    c.write(root / 'CLEAR_matches.csv', matches)
    assert len(frames) == len(methods) * sum(q['validation_frames'] for q in split.values())
    return combined
