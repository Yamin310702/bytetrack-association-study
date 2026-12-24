"""GT-free candidate features and unmatched-aware own Hungarian assignment."""
import protocol as p
import numpy as np
from assignment import iou_matrix, hungarian
from model import sample_regions
import torch


def descriptors(p3, boxes, transform):
    if len(boxes) == 0:
        return np.empty((0, 64), np.float32)
    b = np.asarray(boxes[:, :4], dtype=np.float32).copy()
    b[:, [0, 2]] = (b[:, [0, 2]] * transform['sx'] + transform['left']) / 320
    b[:, [1, 3]] = (b[:, [1, 3]] * transform['sy'] + transform['top']) / 320
    sampled = sample_regions(p3, torch.zeros(len(b), dtype=torch.long), torch.from_numpy(b))
    value = sampled.reshape(-1, 64, 3, 3).mean((-1, -2)).cpu().numpy().copy()
    norm = np.linalg.norm(value, axis=1, keepdims=True)
    return np.divide(value, norm, out=np.zeros_like(value), where=norm > 1e-8)


def build(tracker, tracks, indices, predictions, detections, vectors):
    if not tracks or not indices:
        return None
    boxes = detections[indices, :4]
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    widths = boxes[:, 2:] - boxes[:, :2]
    overlap = iou_matrix([predictions[t.id] for t in tracks], boxes)
    allowed = np.zeros(overlap.shape, bool)
    pair = np.zeros((*overlap.shape, 15), np.float32)
    query = np.zeros((len(tracks), 8), np.float32)
    for i, track in enumerate(tracks):
        old_wh = track.box[2:] - track.box[:2]
        center = (predictions[track.id][:2] + predictions[track.id][2:]) / 2
        delta = (centers - center) / old_wh
        ratios = widths / old_wh
        distance = np.linalg.norm(delta, axis=1)
        allowed[i] = (distance <= 2) & (ratios >= .25).all(1) & (ratios <= 4).all(1)
        elapsed = tracker.frame - track.last_seen
        sigma = np.sqrt(np.maximum(np.diag(track.filter.P)[:2], 0)) / old_wh
        history = track.history
        velocity = ((history[-1][1][:2] + history[-1][1][2:]) / 2 -
                    (history[-2][1][:2] + history[-2][1][2:]) / 2) / (history[-1][0] - history[-2][0]) / old_wh
        candidates = np.flatnonzero(allowed[i])
        order = sorted(overlap[i, candidates], reverse=True)
        for j in candidates:
            other = [overlap[i, k] for k in candidates if k != j]
            pair[i, j] = [overlap[i, j], *delta[j], *np.log(ratios[j]), distance[j],
                          detections[indices[j], 4], elapsed / tracker.fps, *sigma,
                          history[-1][2], overlap[i, j] - max(other, default=0.),
                          0., np.log1p(len(candidates)), elapsed / 8]
        query[i] = [elapsed / tracker.fps, history[-1][2], np.log1p(len(candidates)),
                    order[0] if order else 0., order[0] - (order[1] if len(order) > 1 else 0.) if order else 0.,
                    *sigma, np.linalg.norm(velocity)]
    for i, j in zip(*np.nonzero(allowed)):
        pair[i, j, 12] = overlap[i, j] - max([overlap[k, j] for k in range(len(tracks)) if k != i and allowed[k, j]], default=0.)
    return dict(pair=pair, query=query, overlap=overlap, allowed=allowed,
                source_vectors=np.stack([t.vector for t in tracks]).astype(np.float32),
                candidate_vectors=vectors[indices].copy(), indices=np.asarray(indices))


def assign(inputs, scorer=None, bias=0.):
    if inputs is None:
        return []
    allowed, overlap = inputs['allowed'], inputs['overlap']
    nr, nc = overlap.shape
    residual, none = (np.zeros_like(overlap), np.zeros(nr)) if scorer is None else scorer(inputs)
    advantage = overlap - .1 + residual - none[:, None] - bias
    costs = np.zeros((nr, nc + nr))
    costs[:, :nc] = np.where(allowed, -advantage, 1e6)
    return [(i, j, float(advantage[i, j])) for i, j in hungarian(costs)
            if j < nc and allowed[i, j] and advantage[i, j] > 0]
