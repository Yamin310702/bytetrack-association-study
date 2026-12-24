"""Actual causal rollouts first; GT labels added offline afterwards."""
import json
import hashlib
import protocol as p
from tracker import Tracker
import features
import numpy as np
import torch


def snapshot(scene, policy, storage):
    def observer(tracker, tracks, inputs, detections):
        for i, track in enumerate(tracks):
            columns = np.flatnonzero(inputs['allowed'][i]) if inputs is not None else np.empty(0, int)
            storage.append(dict(scene=scene, policy=policy, frame=tracker.frame, track_id=track.id,
                history=[(f, box.copy(), score) for f, box, score in track.history[-2:]],
                reserved_boxes=np.asarray([t.box.copy() for t in tracker.tracks
                    if t.confirmed and t.last_seen == tracker.frame]).reshape(-1, 4),
                source_vector=track.vector.copy(),
                pair=inputs['pair'][i, columns].copy() if len(columns) else np.empty((0, 15), np.float32),
                query=inputs['query'][i].copy() if inputs is not None else np.zeros(8, np.float32),
                candidate_vectors=inputs['candidate_vectors'][columns].copy() if len(columns) else np.empty((0, 64), np.float32),
                candidate_boxes=detections[inputs['indices'][columns], :4].copy() if len(columns) else np.empty((0, 4)),
                candidate_indices=inputs['indices'][columns].copy() if len(columns) else np.empty(0, int)))
    return observer


def unique_owner(box, frame, gt):
    rows = gt[gt[:, 0] == frame]
    b = rows[:, 2:6].copy()
    b[:, 2:] += b[:, :2]
    overlaps = p.prior.source.iou_matrix([box], b)[0]
    valid = (rows[:, 6] != 0) & (rows[:, 7] == 1) & (rows[:, 4] > 0) & (rows[:, 5] > 0)
    if ((overlaps >= .5) & ~valid).any():
        return None
    owners = np.flatnonzero((overlaps >= .5) & valid)
    return int(rows[owners[0], 1]) if len(owners) == 1 else None


def main():
    p.freeze()
    assert not (p.OUT / 'groups.json').exists()
    torch.set_num_threads(4)
    model = p.prior.LargeResidual().eval().requires_grad_(False)
    split = json.loads(p.SPLIT.read_text())
    all_groups, audits, duplicate_map, cache_rows = [], [], {}, []
    for part, scenes in [('train', p.TRAIN), ('validation', p.VALIDATION)]:
        for scene in scenes:
            info = split[scene]
            snapshots = []
            trackers = {mode: Tracker(info['fps'], mode=mode, observer=snapshot(scene, mode, snapshots)) for mode in ['off', 'heuristic']}
            cache_boxes, cache_vectors, offsets = [], [], [0]
            for frame in range(1, info['first_original_frame']):
                tensor, transform = p.prior.source.image_runtime.letterbox(p.DATA / scene / 'img1' / f'{frame:06d}.jpg')
                with torch.no_grad():
                    raw = model.detector(tensor)
                    boxes = p.prior.source.image_runtime.detections(raw, transform)
                    vectors = features.descriptors(model.features[0], boxes, transform)
                for tracker in trackers.values():
                    tracker.update(boxes, vectors)
                cache_boxes.append(boxes); cache_vectors.append(vectors); offsets.append(offsets[-1] + len(boxes))
                if frame % 150 == 0:
                    print(part, scene, frame, 'actual rollout frames', flush=True)
            cache = p.OUT / 'source_caches' / (scene + '.npz')
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, boxes=np.concatenate(cache_boxes), vectors=np.concatenate(cache_vectors), offsets=np.asarray(offsets))
            cache_rows.append(dict(scene=scene, partition=part, frames=frame, detections=offsets[-1], sha256=p.digest(cache)))
            # Inference for the entire scene has finished before GT enters labelling.
            gt_path = p.DATA / scene / 'gt/gt.txt'
            gt = np.loadtxt(gt_path, delimiter=',', ndmin=2)
            for query in snapshots:
                labels = np.full(len(query['pair']), -1, np.int8)
                owners = [unique_owner(box, f, gt) for f, box, _ in query['history']]
                source_owner = owners[-1]
                status = 'no_candidates' if len(labels) == 0 else 'source_unknown'
                if len(labels) and all(g is not None for g in owners):
                    if owners[0] != owners[1]:
                        status = 'source_conflict'
                    else:
                        for i, box in enumerate(query['candidate_boxes']):
                            owner = unique_owner(box, query['frame'], gt)
                            if owner is not None:
                                labels[i] = int(owner == source_owner)
                        if (labels == 1).any():
                            status = 'positive_complete' if (labels >= 0).all() else 'positive_partial'
                        elif (labels == 0).all():
                            status = 'verified_no_match'
                        else:
                            status = 'partial_negative_or_unknown'
                audit = dict(partition=part, sequence=scene, policy=query['policy'], frame=query['frame'],
                             track_id=query['track_id'], elapsed=query['frame'] - query['history'][-1][0],
                             candidates=len(labels), known_positive=int((labels == 1).sum()),
                             known_negative=int((labels == 0).sum()), unknown=int((labels < 0).sum()),
                             source_GT=source_owner, status=status)
                if status.startswith('positive') or status == 'verified_no_match':
                    h = hashlib.sha256(f'{scene}:{query["frame"]}'.encode())
                    for array in [query['pair'], query['query'], query['source_vector'], query['candidate_vectors']]:
                        h.update(np.asarray(array, np.float32).tobytes())
                    key = h.hexdigest()
                    if key in duplicate_map:
                        old = all_groups[duplicate_map[key]]
                        assert old['labels'] == labels.tolist()
                        old['policies'].append(query['policy'])
                        audit['retained'] = False
                        audit['duplicate_of'] = old['group_id']
                    else:
                        group = dict(group_id=len(all_groups), partition=part, scene=scene, frame=query['frame'],
                                     source_GT=source_owner, status=status, policies=[query['policy']],
                                     pair=query['pair'].tolist(), query=query['query'].tolist(),
                                     source_vector=query['source_vector'].tolist(), candidate_vectors=query['candidate_vectors'].tolist(),
                                     labels=labels.tolist(), candidate_indices=query['candidate_indices'].tolist())
                        duplicate_map[key] = len(all_groups)
                        all_groups.append(group)
                        audit['retained'] = True
                else:
                    audit['retained'] = False
                audits.append(audit)
            print(scene, 'offline labels completed', len(snapshots), 'raw actual queries', flush=True)
    p.save(p.OUT / 'groups.json', all_groups)
    p.write(p.OUT / 'query_audit.csv', audits)
    p.write(p.OUT / 'source_cache_inventory.csv', cache_rows)
    summary = {}
    for part in ['train', 'validation']:
        groups = [g for g in all_groups if g['partition'] == part]
        summary[part] = dict(groups=len(groups), positive=sum(g['status'].startswith('positive') for g in groups),
                             no_match=sum(g['status'] == 'verified_no_match' for g in groups),
                             known_positive=sum(g['labels'].count(1) for g in groups),
                             known_negative=sum(g['labels'].count(0) for g in groups),
                             unknown=sum(g['labels'].count(-1) for g in groups))
    p.save(p.OUT / 'collection_checks.json', dict(summary=summary, raw_actual_queries=len(audits),
           retained_groups=len(all_groups), duplicate_queries=sum('duplicate_of' in a for a in audits),
           no_simulated_gaps=True, GT_only_after_scene_rollout=True,
           unknown_never_forced_negative=True, source_owner_conflicts_excluded=True,
           original_existing_stages_keep_first_use=True, groups_sha256=p.digest(p.OUT / 'groups.json')))
    print('COLLECTION', summary, flush=True)


if __name__ == '__main__':
    main()
