"""Screen saved predictions for visual inspection; not an evaluation metric."""
import numpy as np

def load_rows(path, columns):
    return np.loadtxt(path, delimiter=',', ndmin=2) if path.stat().st_size else np.empty((0, columns))

def overlaps(a, b, use_ioa=False):
    a = np.asarray(a).reshape(-1, 4)
    b = np.asarray(b).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    a2, b2 = a[:, :2] + a[:, 2:], b[:, :2] + b[:, 2:]
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a2[:, None, :], b2[None, :, :])
    inter = np.maximum(hi - lo, 0).prod(axis=2)
    area_a = a[:, 2:].prod(axis=1)[:, None]
    if use_ioa:
        denominator = np.broadcast_to(area_a, inter.shape)
    else:
        denominator = area_a + b[:, 2:].prod(axis=1)[None, :] - inter
    return inter / np.maximum(denominator, 1e-9)

def max_overlap(a, b, use_ioa=False):
    values = overlaps(a, b, use_ioa)
    return values.max(axis=1) if len(b) else np.zeros(len(a))

def screen_candidates(root, sequences, info_by_seq):
    events = []
    for seq in sequences:
        gt = load_rows(root/'gt'/seq/'gt/gt.txt', 9)
        full = load_rows(root/'trackers/full_bytetrack/data'/f'{seq}.txt', 10)
        high = load_rows(root/'trackers/high_only/data'/f'{seq}.txt', 10)
        for frame in range(1, info_by_seq[seq]['validation_frames'] + 1):
            g = gt[gt[:, 0] == frame]
            f = full[full[:, 0] == frame]
            h = high[high[:, 0] == frame]
            valid = g[(g[:, 6] == 1) & (g[:, 7] == 1) & (g[:, 8] >= .4)]
            if len(valid) and len(f):
                similarity = overlaps(valid[:, 2:6], f[:, 2:6])
                best = similarity.argmax(axis=1)
                full_iou = similarity[np.arange(len(valid)), best]
                high_iou = max_overlap(valid[:, 2:6], h[:, 2:6])
                # Low-score output supports a possible second-association recovery.
                selected = np.flatnonzero((full_iou >= .5) & (high_iou < .3) & (f[best, 6] < .6))
                for k in selected:
                    row = valid[k]; prediction = f[best[k]]
                    events.append(dict(kind='help_candidate', sequence=seq, frame=frame,
                        gt_id=int(row[1]), full_id=int(prediction[1]), x=float(row[2]),y=float(row[3]),
                        w=float(row[4]),h=float(row[5]),full_iou=float(full_iou[k]),
                        high_iou=float(high_iou[k]),score=float(prediction[6])))
            if len(f):
                scored = g[(g[:, 6] == 1) & (g[:, 7] == 1)]
                ignored = g[(g[:, 6] != 1) | (g[:, 7] != 1)]
                any_iou = max_overlap(f[:, 2:6], g[:, 2:6])
                ignore_ioa = max_overlap(f[:, 2:6], ignored[:, 2:6], use_ioa=True)
                high_iou = max_overlap(f[:, 2:6], h[:, 2:6])
                selected = np.flatnonzero((any_iou < .1) & (ignore_ioa < .5) & (high_iou < .3))
                for k in selected:
                    row = f[k]
                    events.append(dict(kind='risk_candidate', sequence=seq, frame=frame,
                        gt_id=-1,full_id=int(row[1]),x=float(row[2]),y=float(row[3]),
                        w=float(row[4]),h=float(row[5]),full_iou=float(any_iou[k]),
                        high_iou=float(high_iou[k]),score=float(row[6])))
    # Group adjacent frames involving the same GT and full-tracker ID.
    grouped = {}
    for event in events:
        key = (event['kind'],event['sequence'],event['gt_id'],event['full_id'])
        grouped.setdefault(key,[]).append(event)
    clips = []
    for key, group in grouped.items():
        group.sort(key=lambda e:e['frame'])
        segments = []
        for event in group:
            if not segments or event['frame'] != segments[-1][-1]['frame'] + 1:
                segments.append([])
            segments[-1].append(event)
        for segment in segments:
            if len(segment) < 3:
                continue
            middle = segment[len(segment)//2]
            info = info_by_seq[middle['sequence']]
            clips.append(dict(middle,start_frame=segment[0]['frame'],end_frame=segment[-1]['frame'],
                length=len(segment),original_frame=info['first_original_frame']+middle['frame']-1))
    return sorted(clips,key=lambda e:(e['kind'],-e['length'],e['sequence'],e['frame']))
