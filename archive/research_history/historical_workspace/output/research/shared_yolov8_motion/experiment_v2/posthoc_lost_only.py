"""Explicit post-hoc mechanism diagnostic; not independent validation."""
import json
import csv
import common as a
import inference as runtime
from tracker_adapter import create
import torch
import numpy as np


def main():
    torch.set_num_threads(4)
    method = 'joint_lost_only_MLP'
    folder = a.OUT / 'MOT17/trackers' / method / 'data'
    folder.mkdir(parents=True, exist_ok=False)
    a.save(a.OUT / 'posthoc_plan.json', dict(reason='After primary evaluation, conditional runtime error worse at elapsed1 but better at2..8; inspect damage from replacing active-track Kalman centres.',
           source_results=['combined_metrics.csv', 'runtime_geometry_summary.csv'],
           rule='Only use same trained joint MLP for confirmed tracks with2<=elapsed<=8; use original KF for elapsed1 and>8.',
           checkpoint='Same joint epoch6; no retraining',
           scope='Same already-inspected625frames; exploratory mechanism diagnostic. Not a held-out confirmation.',
           GT_runtime_inputs=False))
    model = a.SharedMotionModel()
    checkpoint = a.OUT / 'models/joint/final.pt'
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=False)['state_dict'])
    model.eval().requires_grad_(False)
    split = json.loads(a.SPLIT.read_text())
    inventory = []
    for scene in a.TEST:
        info = split[scene]
        cachepath = a.OUT / 'detections/joint' / (scene + '.npz')
        cache = np.load(cachepath)
        tracker, maps, outputs = create(info['fps']), {}, []
        for frame in range(1, info['validation_frames'] + 1):
            original = info['first_original_frame'] + frame - 1
            tensor, transform = runtime.letterbox(a.DATA / scene / 'img1' / f'{original:06d}.jpg')
            with torch.no_grad():
                model.detector(tensor)
                feature = model.features[0].detach().clone()
                centers, audit = runtime.motion_centers(model, tracker, maps, feature, transform, info['fps'])
            allowed = {q['track_id'] for q in audit if q['elapsed'] >= 2}
            centers = {tid: value for tid, value in centers.items() if tid in allowed}
            start, end = cache['offsets'][frame - 1:frame + 1]
            for f, tid, x, y, r, b, score in tracker.update(cache['boxes'][start:end], centers):
                outputs.append([f, tid, x, y, r - x, b - y, score, -1, -1, -1])
            inventory.append(dict(sequence=scene, variant=method, frame=frame, learned_centers=len(centers)))
            maps[frame] = feature
            maps = {f: v for f, v in maps.items() if frame - f < 8}
        target = folder / (scene + '.txt')
        with target.open('w', newline='') as f:
            csv.writer(f).writerows(outputs)
        a.save(target.with_suffix('.json'), dict(checkpoint_sha256=a.digest(checkpoint),
               detections_sha256=a.digest(cachepath), prediction_sha256=a.digest(target)))
        print(scene, 'lost-only diagnostic COMPLETE', flush=True)
    a.write(a.OUT / 'posthoc_frame_inventory.csv', inventory)


if __name__ == '__main__':
    main()
