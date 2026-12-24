"""Replay all raw heads with cached actual descriptors, then audit extra matches offline."""
import json
from collections import Counter
import protocol as p
from tracker import Tracker
from network import AssociationNet
from collect import snapshot, unique_owner
from tracking import hname, nname
import torch
import numpy as np


def main():
    torch.set_num_threads(4)
    methods = {hname(0.): None}
    for arm in p.ARMS:
        for seed in p.SEEDS:
            saved = torch.load(p.OUT / 'models' / f'{arm}_s{seed}/best.pt', map_location='cpu', weights_only=False)
            model = AssociationNet(arm)
            model.load_state_dict(saved['state_dict'])
            methods[nname(f'{arm}_s{seed}', 0.)] = model.scorer()
    split = {s: q for s, q in json.loads(p.SPLIT.read_text()).items() if s in p.TEST}
    root = p.OUT / 'tracking/evaluation'
    matched = {(r['variant'], r['sequence'], int(r['frame']), int(r['track_id'])): int(r['gt_id'])
               for r in p.read(root / 'CLEAR_matches.csv')}
    loader = p.module('association_replay_eval_loader', p.ROOT / 'stage2_score_experiment/run.py')
    cls, _ = loader.evaluator_modules(p.ROOT / 'custom_opencv_tracker/full_video_study/vendor')
    cfg = cls.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(p.ROOT / 'detector_pipeline_swap/results/common_gt'),
               TRACKERS_FOLDER=str(root / 'MOT17/trackers'), TRACKERS_TO_EVAL=list(methods),
               BENCHMARK='MOT17', SPLIT_TO_EVAL='train', SKIP_SPLIT_FOL=True,
               DO_PREPROC=True, PRINT_CONFIG=False, SEQ_INFO={s: q['validation_frames'] for s, q in split.items()})
    dataset = cls(cfg)
    case_rows = []
    for scene, info in split.items():
        cache = np.load(root / 'detections' / (scene + '.npz'))
        for method, scorer in methods.items():
            observed = []
            tracker = Tracker(info['fps'], mode='heuristic' if scorer is None else 'neural', scorer=scorer,
                              observer=snapshot(scene, method, observed))
            outputs = []
            for start, end in zip(cache['offsets'][:-1], cache['offsets'][1:]):
                for f, tid, x, y, r, b, score in tracker.update(cache['boxes'][start:end], cache['vectors'][start:end]):
                    outputs.append([f, tid, x, y, r - x, b - y, score, -1, -1, -1])
            archive = np.loadtxt(root / 'MOT17/trackers' / method / 'data' / (scene + '.txt'), delimiter=',', ndmin=2)
            np.testing.assert_array_equal(np.asarray(outputs), archive)
            # GT and evaluator preprocessing enter only after this causal replay.
            gt = np.loadtxt(p.ROOT / 'detector_pipeline_swap/results/common_gt' / scene / 'gt/gt.txt', delimiter=',', ndmin=2)
            data = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(method, scene), 'pedestrian')
            valid_track_ids = [set(int(v) for v in ids) for ids in data['original_tracker_ids']]
            queries = {(q['frame'], q['track_id']): q for q in observed}
            for event in tracker.extra_events:
                f, tid, index = event['frame'], event['track_id'], event['det_index']
                query = queries[f, tid]
                owners = [unique_owner(box, old_frame, gt) for old_frame, box, _ in query['history']]
                j = int(np.flatnonzero(query['candidate_indices'] == index)[0])
                current = unique_owner(query['candidate_boxes'][j], f, gt)
                reserved_owners = {unique_owner(box, f, gt) for box in query['reserved_boxes']}
                already_covered = current is not None and current in reserved_owners
                relation = ('source_unknown' if any(v is None for v in owners) else
                            'source_conflict' if owners[0] != owners[1] else
                            'candidate_unknown' if current is None else
                            'same_source_person' if current == owners[-1] else 'other_person')
                key = method, scene, f, tid
                outcome = 'TP' if key in matched else 'FP' if tid in valid_track_ids[f - 1] else 'removed_ignore'
                case_rows.append(dict(sequence=scene, variant=method, frame=f, track_id=tid,
                                      elapsed=event['elapsed'], det_index=index,
                                      source_GT=owners[-1], candidate_GT=current, relation=relation,
                                      candidate_GT_already_output_by_original_stages=already_covered,
                                      CLEAR_outcome=outcome, advantage=event['advantage']))
            print(scene, method, 'replay exact', len(tracker.extra_events), 'extra matches', flush=True)
    p.write(p.OUT / 'extra_match_cases.csv', case_rows)
    summary = []
    for method in methods:
        rows = [r for r in case_rows if r['variant'] == method]
        counts = Counter(r['relation'] for r in rows)
        summary.append(dict(variant=method, extra_matches=len(rows),
             TP=sum(r['CLEAR_outcome'] == 'TP' for r in rows), FP=sum(r['CLEAR_outcome'] == 'FP' for r in rows),
             removed_ignore=sum(r['CLEAR_outcome'] == 'removed_ignore' for r in rows),
             FP_with_source_unknown=sum(r['CLEAR_outcome'] == 'FP' and r['relation'] == 'source_unknown' for r in rows),
             candidate_GT_already_covered=sum(r['candidate_GT_already_output_by_original_stages'] for r in rows),
             **{k: counts[k] for k in ['same_source_person', 'other_person', 'source_unknown', 'source_conflict', 'candidate_unknown']}))
    p.write(p.OUT / 'extra_match_summary.csv', summary)
    p.save(p.OUT / 'replay_checks.json', dict(all7_methods_all625_cached_replays_exact=True,
           GT_only_after_replay=True, unknown_source_not_assumed_false=True,
           extra_output_FP_uses_native_preprocessed_tracker_ids=True,
           immediate_extra_matches_separate_from_later_rollout_effects=True))


if __name__ == '__main__':
    main()
