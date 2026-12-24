"""GT-free full-window inference, same frame detections for each KF/MLP pair."""
import json
import time
import cv2
import common as a
import torch
import numpy as np
from tracker_adapter import create
from ultralytics.utils.nms import non_max_suppression


def letterbox(path):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    h, w = image.shape[:2]
    scale = min(a.SIZE / h, a.SIZE / w)
    rw, rh = round(w * scale), round(h * scale)
    left, top = (a.SIZE - rw) // 2, (a.SIZE - rh) // 2
    canvas = np.full((a.SIZE, a.SIZE, 3), 114, np.uint8)
    canvas[top:top + rh, left:left + rw] = cv2.resize(image, (rw, rh))
    tensor = torch.from_numpy(canvas[..., ::-1].copy()).permute(2, 0, 1).float()[None] / 255
    return tensor, dict(width=w, height=h, sx=rw / w, sy=rh / h, left=left, top=top)


def detections(raw, transform):
    det = non_max_suppression(raw, conf_thres=.1, iou_thres=.7, classes=[0], max_det=1000)[0]
    values = det[:, :5].cpu().numpy().copy()
    values[:, [0, 2]] = (values[:, [0, 2]] - transform['left']) / transform['sx']
    values[:, [1, 3]] = (values[:, [1, 3]] - transform['top']) / transform['sy']
    values[:, [0, 2]] = np.clip(values[:, [0, 2]], 0, transform['width'])
    values[:, [1, 3]] = np.clip(values[:, [1, 3]], 0, transform['height'])
    keep = (values[:, 2:4] > values[:, :2]).all(1)
    return values[keep]


def motion_centers(model, tracker, maps, current, transform, fps):
    frame = tracker.frame + 1
    tracks = [t for t in tracker.tracks if t.confirmed and
              1 <= frame - t.last_seen <= 8 and t.last_seen in maps]
    if not tracks:
        return {}, []
    boxes = np.asarray([t.box for t in tracks], dtype=np.float32)
    norm = boxes.copy()
    norm[:, [0, 2]] = (norm[:, [0, 2]] * transform['sx'] + transform['left']) / a.SIZE
    norm[:, [1, 3]] = (norm[:, [1, 3]] * transform['sy'] + transform['top']) / a.SIZE
    sources = sorted({t.last_seen for t in tracks})
    indices = torch.tensor([sources.index(t.last_seen) for t in tracks])
    old_maps = torch.cat([maps[f] for f in sources])
    dt = torch.tensor([(frame - t.last_seen) / fps for t in tracks])
    delta = model.motion_from_p3(old_maps, current, torch.tensor(norm), dt, indices).cpu().numpy()
    assert np.isfinite(delta).all()
    center = (boxes[:, :2] + boxes[:, 2:]) / 2 + delta * (boxes[:, 2:] - boxes[:, :2])
    audit = [dict(frame=frame, track_id=t.id, source_frame=t.last_seen,
                  elapsed=frame - t.last_seen, dx=float(d[0]), dy=float(d[1]),
                  center_x=float(c[0]), center_y=float(c[1]),
                  kalman_center_x=float((t.filter.F @ t.filter.x)[0]),
                  kalman_center_y=float((t.filter.F @ t.filter.x)[1]),
                  source_x1=float(t.box[0]), source_y1=float(t.box[1]),
                  source_x2=float(t.box[2]), source_y2=float(t.box[3]))
             for t, d, c in zip(tracks, delta, center)]
    return {t.id: c for t, c in zip(tracks, center)}, audit


def main():
    a.prepare()
    assert (a.OUT / 'adapter_checks.json').exists()
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    split = json.loads(a.SPLIT.read_text())
    all_frames, all_events, all_motion, caches = [], [], [], []
    for arm, systems in [('frozen', ['pretrained_KF', 'frozen_MLP']),
                         ('detector_only', ['detector_only_KF']),
                         ('joint', ['joint_KF', 'joint_MLP'])]:
        torch.manual_seed(a.SEED)
        model = a.SharedMotionModel()
        checkpoint = a.OUT / 'models' / arm / 'final.pt'
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=False)['state_dict'], strict=True)
        model.eval().requires_grad_(False)
        for scene in a.TEST:
            info = split[scene]
            trackers = {name: create(info['fps']) for name in systems}
            rows = {name: [] for name in systems}
            maps, chunks, offsets = {}, [], [0]
            started = time.perf_counter()
            for frame in range(1, info['validation_frames'] + 1):
                original = info['first_original_frame'] + frame - 1
                tensor, transform = letterbox(a.DATA / scene / 'img1' / f'{original:06d}.jpg')
                with torch.no_grad():
                    raw = model.detector(tensor)
                    feature = model.features[0].detach().clone()
                    boxes = detections(raw, transform)
                    frozen = boxes.copy()
                    for name, tracker in trackers.items():
                        centers = {}
                        if name.endswith('_MLP'):
                            centers, audit = motion_centers(model, tracker, maps, feature, transform, info['fps'])
                            all_motion.extend(dict(sequence=scene, variant=name, **q) for q in audit)
                        output = tracker.update(boxes, centers)
                        np.testing.assert_array_equal(boxes, frozen)
                        for f, tid, x, y, r, b, score in output:
                            rows[name].append([f, tid, x, y, r - x, b - y, score, -1, -1, -1])
                        all_frames.append(dict(sequence=scene, variant=name, frame=frame,
                                               original_frame=original, detections=len(boxes),
                                               outputs=len(output), motion_predictions=len(centers)))
                    maps[frame] = feature
                    maps = {f: value for f, value in maps.items() if frame - f < 8}
                chunks.append(boxes)
                offsets.append(offsets[-1] + len(boxes))
                if frame % 100 == 0:
                    print(arm, scene, frame, '/', info['validation_frames'], flush=True)
            cache = a.OUT / 'detections' / arm / (scene + '.npz')
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, boxes=np.concatenate(chunks), offsets=np.asarray(offsets))
            for name, tracker in trackers.items():
                target = a.OUT / 'MOT17/trackers' / name / 'data' / (scene + '.txt')
                target.parent.mkdir(parents=True, exist_ok=True)
                import csv
                with target.open('w', newline='') as f:
                    csv.writer(f).writerows(rows[name])
                a.save(target.with_suffix('.json'), dict(checkpoint_sha256=a.digest(checkpoint),
                       detections_sha256=a.digest(cache), prediction_sha256=a.digest(target),
                       sequence=scene, frames=info['validation_frames']))
                all_events.extend(dict(sequence=scene, variant=name, **e) for e in tracker.events)
            caches.append(dict(arm=arm, sequence=scene, detections=offsets[-1], frames=frame,
                               cache_sha256=a.digest(cache), seconds=time.perf_counter() - started))
            print(arm, scene, 'COMPLETE', flush=True)
    a.write(a.OUT / 'frame_inventory.csv', all_frames)
    a.write(a.OUT / 'tracking_events.csv', all_events)
    a.write(a.OUT / 'motion_predictions.csv', all_motion)
    a.write(a.OUT / 'detection_inventory.csv', caches)
    assert len(all_frames) == 625 * 5
    a.save(a.OUT / 'inference_checks.json', dict(all3125_frame_entries=True,
           same_detections_within_KF_MLP_pairs=True, predictions_all_finite=True,
           current_GT_inference_inputs=False, reference_GT_inference_inputs=False,
           max_learned_elapsed_frames=8, original_tracking_sources_unchanged=True))


if __name__ == '__main__':
    main()
