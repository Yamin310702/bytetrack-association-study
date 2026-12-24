"""Full-window TrackEval metrics and offline coverage/occlusion diagnostics."""
from collections import defaultdict
import json
import common as a
import numpy as np
from scipy.optimize import linear_sum_assignment
from tracker_adapter import PROJECT
from assignment import iou_matrix


def identity_counts(data):
    potential = np.zeros((data['num_gt_ids'], data['num_tracker_ids']), dtype=np.int64)
    for gt, pred, sim in zip(data['gt_ids'], data['tracker_ids'], data['similarity_scores']):
        rr, cc = np.nonzero(sim >= .5)
        np.add.at(potential, (gt[rr], pred[cc]), 1)
    tp = 0
    if potential.size:
        rr, cc = linear_sum_assignment(potential, maximize=True)
        tp = int(potential[rr, cc].sum())
    ng, nt = int(data['num_gt_dets']), int(data['num_tracker_dets'])
    return dict(IDTP=tp, IDFN=ng - tp, IDFP=nt - tp,
                IDF1=2 * tp / max(1, ng + nt), IDR=tp / max(1, ng), IDP=tp / max(1, nt))


def xyxy(xywh):
    out = np.asarray(xywh).copy().reshape(-1, 4)
    out[:, 2:] += out[:, :2]
    return out


def occlusion_episodes(scene):
    path = a.ROOT / 'detector_pipeline_swap/results/common_gt' / scene / 'gt/gt.txt'
    gt = np.loadtxt(path, delimiter=',', ndmin=2)
    gt = gt[(gt[:, 6] != 0) & (gt[:, 7] == 1)]
    episodes = []
    for gid in sorted(set(gt[:, 1].astype(int))):
        rows = {int(r[0]): r for r in gt[gt[:, 1] == gid]}
        for f in sorted(rows):
            if rows[f][8] >= .3 or f - 1 not in rows or rows[f - 1][8] < .3:
                continue
            end = f
            while end in rows and rows[end][8] < .3:
                end += 1
            if end in rows and rows[end][8] >= .3:
                gap = end - f
                bucket = '1' if gap == 1 else '2-4' if gap <= 4 else '5-8' if gap <= 8 else '9+'
                episodes.append(dict(sequence=scene, gt_id=gid, anchor=f - 1,
                                     return_frame=end, low_visibility_frames=gap, bucket=bucket))
    return episodes


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--posthoc', action='store_true')
    args = parser.parse_args()
    assert (a.OUT / 'inference_checks.json').exists()
    plan = a.protocol()
    if args.posthoc:
        plan['systems'] = ['joint_lost_only_MLP']
    prefix = 'posthoc_' if args.posthoc else ''
    split = {s: q for s, q in json.loads(a.SPLIT.read_text()).items() if s in a.TEST}
    loader = a.module('shared_yolo_trackeval_loader', a.ROOT / 'stage2_score_experiment/run.py')
    evaluator = a.ROOT / 'custom_opencv_tracker/full_video_study/vendor'
    dataset_class, metrics = loader.evaluator_modules(evaluator)
    cfg = dataset_class.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(a.ROOT / 'detector_pipeline_swap/results/common_gt'),
               TRACKERS_FOLDER=str(a.OUT / 'MOT17/trackers'),
               TRACKERS_TO_EVAL=plan['systems'], BENCHMARK='MOT17', SPLIT_TO_EVAL='train',
               SKIP_SPLIT_FOL=True, DO_PREPROC=True, PRINT_CONFIG=False,
               SEQ_INFO={s: q['validation_frames'] for s, q in split.items()})
    dataset = dataset_class(cfg)
    arms = dict(pretrained_KF='frozen', frozen_MLP='frozen', detector_only_KF='detector_only', joint_KF='joint', joint_MLP='joint')
    arms['joint_lost_only_MLP'] = 'joint'
    rows, frames, switches, decomposition, recoveries = [], [], [], [], []
    for system in plan['systems']:
        results = {m.get_name(): {} for m in metrics}
        for scene, info in split.items():
            predictions = a.OUT / 'MOT17/trackers' / system / 'data' / (scene + '.txt')
            provenance = json.loads(predictions.with_suffix('.json').read_text())
            assert a.digest(predictions) == provenance['prediction_sha256']
            data = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(system, scene), 'pedestrian')
            hits = defaultdict(dict)
            metrics[0].observe_match = lambda f, t, g, v, sw: hits[int(f)].__setitem__(int(g), (int(t), float(v), bool(sw)))
            results['CLEAR'][scene] = metrics[0].eval_sequence(data)
            results['HOTA'][scene] = metrics[1].eval_sequence(data)
            results['Identity'][scene] = identity_counts(data)
            official_identity = metrics[2].eval_sequence(data)
            for k, value in results['Identity'][scene].items():
                assert abs(value - official_identity[k]) < 1e-9
            cache = np.load(a.OUT / 'detections' / arms[system] / (scene + '.npz'))
            no_box, box_present, low_gt, low_hit = 0, 0, 0, 0
            raw_gt = np.loadtxt(a.ROOT / 'detector_pipeline_swap/results/common_gt' / scene / 'gt/gt.txt', delimiter=',', ndmin=2)
            visible = {(int(r[0]), int(r[1])): r[8] for r in raw_gt if r[6] != 0 and r[7] == 1}
            last, totals = {}, dict(FP=0, FN=0, IDSW=0)
            for frame in range(1, info['validation_frames'] + 1):
                start, end = cache['offsets'][frame - 1:frame + 1]
                boxes = cache['boxes'][start:end, :4]
                gt_boxes = xyxy(data['gt_dets'][frame - 1])
                overlap = iou_matrix(gt_boxes, boxes)
                support = (overlap >= .5).any(1)
                original_gt = data['original_gt_ids'][frame - 1]
                for i, gid in enumerate(original_gt):
                    if int(gid) not in hits[frame]:
                        if support[i]:
                            box_present += 1
                        else:
                            no_box += 1
                    if visible.get((frame, int(gid)), 1.) < .3:
                        low_gt += 1
                        low_hit += int(int(gid) in hits[frame])
                tp = len(hits[frame])
                fp = len(data['tracker_ids'][frame - 1]) - tp
                fn = len(data['gt_ids'][frame - 1]) - tp
                ids = sum(q[2] for q in hits[frame].values())
                frames.append(dict(sequence=scene, variant=system, frame=frame, TP=tp, FP=fp, FN=fn, IDSW=ids))
                for key, value in [('FP', fp), ('FN', fn), ('IDSW', ids)]:
                    totals[key] += value
                for gid, (tid, ov, switched) in hits[frame].items():
                    if switched:
                        switches.append(dict(sequence=scene, variant=system, frame=frame,
                            original_frame=info['first_original_frame'] + frame - 1, gt_id=gid,
                            previous_track_id=last[gid][0], new_track_id=tid,
                            matched_output_gap=frame - last[gid][1] - 1, IoU=ov))
                    last[gid] = tid, frame
            clear = results['CLEAR'][scene]
            for key, value in [('FP', 'CLR_FP'), ('FN', 'CLR_FN'), ('IDSW', 'IDSW')]:
                assert totals[key] == int(clear[value])
            assert no_box + box_present == int(clear['CLR_FN'])
            decomposition.append(dict(sequence=scene, variant=system, FN_no_suitable_detection=no_box,
                                     FN_detection_present=box_present, low_visibility_gt=low_gt,
                                     low_visibility_matched=low_hit))
            for episode in occlusion_episodes(scene):
                gid = episode['gt_id']
                anchor, ret = hits[episode['anchor']].get(gid), hits[episode['return_frame']].get(gid)
                outcome = ('anchor_unmatched' if anchor is None else 'return_unmatched' if ret is None
                           else 'same_ID' if anchor[0] == ret[0] else 'changed_ID')
                recoveries.append(dict(variant=system, **episode, outcome=outcome))
        for m in metrics:
            results[m.get_name()]['COMBINED_SEQ'] = m.combine_sequences(results[m.get_name()])
        for scene in list(split) + ['COMBINED_SEQ']:
            clear, hota, identity = [results[n][scene] for n in ['CLEAR', 'HOTA', 'Identity']]
            row = dict(sequence=scene, variant=system, FP=int(clear['CLR_FP']), FN=int(clear['CLR_FN']),
                       IDSW=int(clear['IDSW']), Frag=int(clear['Frag']),
                       IDF1=100 * float(identity['IDF1']), HOTA=100 * float(np.mean(hota['HOTA'])),
                       IDTP=int(identity['IDTP']), IDFP=int(identity['IDFP']), IDFN=int(identity['IDFN']))
            rows.append(row)
        print(rows[-1], flush=True)
    a.write(a.OUT / (prefix + 'metrics.csv'), rows)
    a.write(a.OUT / (prefix + 'combined_metrics.csv'), [r for r in rows if r['sequence'] == 'COMBINED_SEQ'])
    a.write(a.OUT / (prefix + 'frame_audit.csv'), frames)
    a.write(a.OUT / (prefix + 'IDSW_events.csv'), switches)
    a.write(a.OUT / (prefix + 'FN_decomposition.csv'), decomposition)
    a.write(a.OUT / (prefix + 'occlusion_recovery.csv'), recoveries)
    recovery_summary = []
    for system in plan['systems']:
        for bucket in ['ALL', '1', '2-4', '5-8', '9+']:
            subset = [q for q in recoveries if q['variant'] == system and (bucket == 'ALL' or q['bucket'] == bucket)]
            counts = {k: sum(q['outcome'] == k for q in subset)
                      for k in ['same_ID', 'changed_ID', 'anchor_unmatched', 'return_unmatched']}
            recovery_summary.append(dict(variant=system, bucket=bucket, episodes=len(subset), **counts))
    a.write(a.OUT / (prefix + 'occlusion_summary.csv'), recovery_summary)
    assert len(frames) == 625 * len(plan['systems'])
    a.save(a.OUT / (prefix + 'evaluation_checks.json'), dict(full625_frames_per_method=True,
           frame_counts_match_CLEAR=True, FN_buckets_sum_exactly_to_FN=True,
           compact_identity_counts_equal_pinned_TrackEval=True,
           sequence_identity_continuity_preserved=True, no_chunk_metric_averaging=True,
           systems=len(plan['systems']),
           evaluation_scene_scores_not_used_for_selection=not args.posthoc,
           exploratory_posthoc_rule=args.posthoc,
           prior_exposure='All scenes previously examined; development evidence only'))


if __name__ == '__main__':
    main()
