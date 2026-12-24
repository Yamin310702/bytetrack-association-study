"""Real detection-based source KF states + simulated no-observation gaps.

Rollout sees images/detections only. GT is applied after rollout for labels.
"""
import copy
import json
import settings as s
import contexts
import numpy as np
import torch


def owner(box, frame, gt):
    rows = gt[gt[:, 0] == frame]
    boxes = rows[:, 2:6].copy()
    boxes[:, 2:] += boxes[:, :2]
    hits = np.flatnonzero(s.iou_matrix([box], boxes)[0] >= .5)
    return rows[hits[0]] if len(hits) == 1 else None


def main():
    s.freeze()
    assert not (s.OUT / 'data_inventory.json').exists(), 'Collection already completed'
    torch.set_num_threads(4)
    split = json.loads(s.SPLIT.read_text())
    warm = s.prior.SharedMotionModel()
    warm.load_state_dict(torch.load(s.WARM, map_location='cpu', weights_only=False)['state_dict'])
    warm.eval().requires_grad_(False)
    records, skipped = [], []
    for partition, scenes, count in [('train', s.TRAIN, 20), ('validation', s.VALIDATION, 8)]:
        for scene in scenes:
            info = split[scene]
            anchors = np.linspace(30, info['first_original_frame'] - 12, count, dtype=int).tolist()
            tracker, histories, snapshots = s.create(info['fps']), {}, {}
            for frame in range(1, max(anchors) + 1):
                tensor, tr = s.image_runtime.letterbox(s.DATA / scene / 'img1' / f'{frame:06d}.jpg')
                with torch.no_grad():
                    raw = warm.detector(tensor)
                    detections = s.image_runtime.detections(raw, tr)
                tracker.update(detections)
                contexts.observe(tracker, detections, histories)
                if frame in anchors:
                    snapshots[frame] = [(copy.deepcopy(t), copy.deepcopy(histories[t.id]))
                                        for t in tracker.tracks if t.confirmed and t.last_seen == frame
                                        and len(histories.get(t.id, [])) >= 2]
                if frame % 150 == 0:
                    print(partition, scene, 'GT-free rollout', frame, flush=True)
            # Offline GT labelling starts here, after this scene's source rollout.
            gt_path = s.DATA / scene / 'gt/gt.txt'
            gt = np.loadtxt(gt_path, delimiter=',', ndmin=2)
            gt = gt[(gt[:, 6] != 0) & (gt[:, 7] == 1) & (gt[:, 4] > 0) & (gt[:, 5] > 0)]
            for source in anchors:
                for gap in [1, 2, 4, 8]:
                    descriptors, targets, ids = [], [], []
                    for original, history in snapshots[source]:
                        old_owner = owner(original.box, source, gt)
                        before = owner(history[-2]['box'], history[-2]['frame'], gt)
                        if old_owner is None or before is None or old_owner[1] != before[1] or old_owner[8] < .3:
                            continue
                        current = gt[(gt[:, 0] == source + gap) & (gt[:, 1] == old_owner[1])]
                        if len(current) != 1 or current[0, 8] < .3:
                            continue
                        track = copy.deepcopy(original)
                        for _ in range(gap - 1):
                            track.filter.predict()
                        descriptor = contexts.describe(track, {track.id: history}, source + gap, info['fps'], tr)
                        current_center = current[0, 2:4] + current[0, 4:6] / 2
                        wh = original.box[2:] - original.box[:2]
                        target = (current_center - descriptor['kf_center']) / wh
                        descriptors.append(descriptor)
                        targets.append(target)
                        ids.append(int(old_owner[1]))
                    if not descriptors:
                        skipped.append(dict(partition=partition, scene=scene, source_frame=source, gap=gap,
                                            reason='No uniquely anchored consistent supervised track'))
                        continue
                    pair, metadata = s.prior.load_pair(s.DATA, scene, source, gap, s.SIZE)
                    target_path = s.OUT / 'pairs' / partition / f'{scene}_{source:06d}_g{gap}.npz'
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    values = {k: v.numpy() for k, v in pair.items() if k in ['batch_idx', 'cls', 'bboxes']}
                    values.update(img=(pair['img'].numpy() * 255).round().astype(np.uint8),
                                  previous_boxes=np.stack([d['previous_boxes'] for d in descriptors]),
                                  kf_boxes=np.stack([d['kf_boxes'] for d in descriptors]),
                                  context=np.stack([d['context'] for d in descriptors]),
                                  target=np.asarray(targets, dtype=np.float32),
                                  label_GT_ids=np.asarray(ids, dtype=np.int64))
                    np.savez_compressed(target_path, **values)
                    records.append(dict(partition=partition, scene=scene, source_frame=source,
                                        current_frame=source + gap, gap=gap, objects=len(targets),
                                        target_outside_bound=int((np.abs(targets) > .25).any(1).sum()),
                                        path=str(target_path.relative_to(s.OUT)), sha256=s.digest(target_path),
                                        images=metadata['images'], gt_sha256=metadata['gt_sha256']))
            print(partition, scene, 'pairs built', sum(r['scene'] == scene for r in records), flush=True)
    train = np.concatenate([np.load(s.OUT / r['path'])['context'] for r in records if r['partition'] == 'train'])
    mean, std = train.mean(0), np.maximum(train.std(0), .05)
    s.save(s.OUT / 'scaler.json', dict(mean=mean.tolist(), std=std.tolist(),
           features=s.NAMES, source='Training contexts only; no validation/evaluation normalization'))
    inventory = dict(records=records, skipped=skipped,
         totals={part: dict(pairs=sum(r['partition'] == part for r in records),
                           objects=sum(r['objects'] for r in records if r['partition'] == part))
                 for part in ['train', 'validation']},
         GT_used_only_after_rollout=True, gaps_are_simulated=True,
         no_scene_overlap=True, source_KF_is_own_tracker=True)
    s.save(s.OUT / 'data_inventory.json', inventory)
    print(inventory['totals'], flush=True)


if __name__ == '__main__':
    main()
