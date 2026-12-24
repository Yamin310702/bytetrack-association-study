"""Offline diagnostics, without using evaluation results to retrain/select models."""
from collections import defaultdict
import csv
import json
import common as a
import torch
import numpy as np
import inference as runtime
from tracker_adapter import create
from assignment import iou_matrix


def rows(path):
    return list(csv.DictReader(path.open()))


def checkpoint_audit():
    torch.manual_seed(a.SEED)
    reference = a.SharedMotionModel().state_dict()
    audits = {}
    prefixes = dict(backbone=[f'detector.model.{i}.' for i in range(10)],
                    neck=[f'detector.model.{i}.' for i in range(10, 22)],
                    detection_head=['detector.model.22.'], motion_head=['motion_head.'])
    for arm in a.ARMS:
        state = torch.load(a.OUT / 'models' / arm / 'final.pt', map_location='cpu', weights_only=False)['state_dict']
        changes = {}
        for name, starts in prefixes.items():
            values = [(state[k] - v).abs().max().item() for k, v in reference.items()
                      if any(k.startswith(prefix) for prefix in starts) and v.is_floating_point()]
            changes[name] = max(values)
        if arm == 'frozen':
            assert all(changes[k] == 0 for k in ['backbone', 'neck', 'detection_head'])
            assert changes['motion_head'] > 0
        elif arm == 'detector_only':
            assert changes['motion_head'] == 0
            assert all(changes[k] > 0 for k in ['backbone', 'neck', 'detection_head'])
        else:
            assert all(v > 0 for v in changes.values())
        audits[arm] = changes
    a.save(a.OUT / 'checkpoint_checks.json', dict(parameter_max_changes=audits,
           frozen_detector_exactly_pretrained=True, detector_only_motion_head_exactly_initial=True,
           joint_updates_all_four_module_groups=True))


def validation_diagnostics():
    specs = json.loads((a.OUT / 'validation_manifest.json').read_text())
    groups = []
    for q in specs:
        b, metadata = a.load_pair(a.DATA, q['scene'], q['frame'], q['gap'], a.SIZE)
        groups.append((q, b))
    all_rows = []
    for arm in ['initial_random_head'] + a.ARMS:
        torch.manual_seed(a.SEED)
        model = a.SharedMotionModel()
        if arm != 'initial_random_head':
            model.load_state_dict(torch.load(a.OUT / 'models' / arm / 'final.pt', map_location='cpu', weights_only=False)['state_dict'])
        model.eval()
        with torch.no_grad():
            for spec, b in groups:
                pred = model(b['img'], b['previous_boxes'], b['dt_seconds'])['displacement']
                error = (pred - b['target_displacement']).square().sum(1).numpy()
                zero = b['target_displacement'].square().sum(1).numpy()
                outside = (b['target_displacement'].abs() > 1).any(1).numpy()
                for i in range(len(error)):
                    all_rows.append(dict(arm=arm, sequence=spec['scene'], previous_frame=spec['frame'], gap=spec['gap'],
                                         object_index=i, squared_error=float(error[i]), zero_squared=float(zero[i]),
                                         current_GT_center_outside_search=bool(outside[i])))
    a.write(a.OUT / 'validation_object_errors.csv', all_rows)
    summary = []
    for arm in ['initial_random_head'] + a.ARMS:
        for gap in ['ALL', 1, 2, 4, 8]:
            subset = [r for r in all_rows if r['arm'] == arm and (gap == 'ALL' or r['gap'] == gap)]
            summary.append(dict(arm=arm, gap=gap, objects=len(subset),
                                normalized_endpoint_RMSE=np.mean([r['squared_error'] for r in subset]) ** .5,
                                zero_RMSE=np.mean([r['zero_squared'] for r in subset]) ** .5,
                                outside_search=sum(r['current_GT_center_outside_search'] for r in subset)))
    a.write(a.OUT / 'validation_gap_metrics.csv', summary)


def replay_joint_audit():
    model = a.SharedMotionModel()
    model.load_state_dict(torch.load(a.OUT / 'models/joint/final.pt', map_location='cpu', weights_only=False)['state_dict'])
    model.eval().requires_grad_(False)
    split = json.loads(a.SPLIT.read_text())
    audit = []
    for scene in a.TEST:
        info = split[scene]
        cache = np.load(a.OUT / 'detections/joint' / (scene + '.npz'))
        tracker, maps, outputs = create(info['fps']), {}, []
        for frame in range(1, info['validation_frames'] + 1):
            original = info['first_original_frame'] + frame - 1
            tensor, transform = runtime.letterbox(a.DATA / scene / 'img1' / f'{original:06d}.jpg')
            with torch.no_grad():
                model.detector(tensor)
                feature = model.features[0].detach().clone()
                centers, details = runtime.motion_centers(model, tracker, maps, feature, transform, info['fps'])
            audit.extend(dict(sequence=scene, **r) for r in details)
            start, end = cache['offsets'][frame - 1:frame + 1]
            for f, tid, x, y, r, b, score in tracker.update(cache['boxes'][start:end], centers):
                outputs.append([f, tid, x, y, r - x, b - y, score, -1, -1, -1])
            maps[frame] = feature
            maps = {f: v for f, v in maps.items() if frame - f < 8}
        previous = np.loadtxt(a.OUT / 'MOT17/trackers/joint_MLP/data' / (scene + '.txt'), delimiter=',', ndmin=2)
        np.testing.assert_array_equal(np.asarray(outputs), previous)
        print(scene, 'diagnostic replay identical', flush=True)
    # Only after the GT-free replay is complete do offline source-owner labels enter.
    gt = {}
    for scene in a.TEST:
        source = np.loadtxt(a.ROOT / 'detector_pipeline_swap/results/common_gt' / scene / 'gt/gt.txt', delimiter=',', ndmin=2)
        source = source[(source[:, 6] != 0) & (source[:, 7] == 1)]
        gt[scene] = {f: r for f in set(source[:, 0].astype(int)) for r in [source[source[:, 0] == f]]}
    labelled = []
    for q in audit:
        source = gt[q['sequence']].get(q['source_frame'], np.empty((0, 9)))
        old_boxes = source[:, 2:6].copy()
        old_boxes[:, 2:] += old_boxes[:, :2]
        box = np.array([q['source_x1'], q['source_y1'], q['source_x2'], q['source_y2']])
        eligible = np.flatnonzero(iou_matrix([box], old_boxes)[0] >= .5)
        if len(eligible) != 1:
            continue
        gid = int(source[eligible[0], 1])
        current = gt[q['sequence']].get(q['frame'], np.empty((0, 9)))
        target = current[current[:, 1] == gid]
        if len(target) != 1:
            continue
        target = target[0]
        center = target[2:4] + target[4:6] / 2
        wh = box[2:] - box[:2]
        neural = np.array([q['center_x'], q['center_y']])
        kalman = np.array([q['kalman_center_x'], q['kalman_center_y']])
        ne = float(np.linalg.norm((neural - center) / wh))
        ke = float(np.linalg.norm((kalman - center) / wh))
        labelled.append(dict(**q, source_owner_GT=gid, current_visibility=float(target[8]),
                             neural_endpoint_error=ne, kalman_endpoint_error=ke,
                             neural_better_than_KF=ne < ke))
    a.write(a.OUT / 'runtime_geometry_diagnostics.csv', labelled)
    summaries = []
    for bucket in ['ALL', '1', '2-4', '5-8']:
        s = [r for r in labelled if bucket == 'ALL' or
             (r['elapsed'] == 1 if bucket == '1' else 2 <= r['elapsed'] <= 4 if bucket == '2-4' else 5 <= r['elapsed'] <= 8)]
        if not s:
            continue
        summaries.append(dict(elapsed=bucket, objects=len(s),
             neural_RMSE=np.mean([r['neural_endpoint_error'] ** 2 for r in s]) ** .5,
             kalman_RMSE=np.mean([r['kalman_endpoint_error'] ** 2 for r in s]) ** .5,
             neural_better_count=sum(r['neural_better_than_KF'] for r in s)))
    a.write(a.OUT / 'runtime_geometry_summary.csv', summaries)
    a.save(a.OUT / 'diagnostic_replay_checks.json', dict(all625_joint_MLP_frames_reproduce_exactly=True,
           raw_runtime_queries=len(audit), unique_source_GT_and_current_GT_labelled=len(labelled),
           offline_GT_only_after_completed_replay=True,
           labels='Unique GT IoU>=.5 owner of last observation; current same GT exists. Conditional diagnostic, not all tracking cases.'))


def main():
    torch.set_num_threads(4)
    checkpoint_audit()
    validation_diagnostics()
    replay_joint_audit()


if __name__ == '__main__':
    main()
