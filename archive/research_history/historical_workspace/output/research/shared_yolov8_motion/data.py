"""Real MOT17 training-pair adapter. Current GT is a training target only."""
from pathlib import Path
import configparser
import hashlib
import cv2
import numpy as np
import torch


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_pair(root, scene, frame, gap=1, size=320):
    assert size % 32 == 0 and gap > 0
    folder = Path(root) / scene
    info = configparser.ConfigParser()
    info.read(folder / 'seqinfo.ini')
    fps = info.getfloat('Sequence', 'frameRate')
    gt = np.loadtxt(folder / 'gt/gt.txt', delimiter=',', ndmin=2)
    images, rows, provenance = [], [], []
    for f in (frame, frame + gap):
        path = folder / 'img1' / f'{f:06d}.jpg'
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        h, w = image.shape[:2]
        scale = min(size / h, size / w)
        rw, rh = round(w * scale), round(h * scale)
        left, top = (size - rw) // 2, (size - rh) // 2
        canvas = np.full((size, size, 3), 114, np.uint8)
        canvas[top:top + rh, left:left + rw] = cv2.resize(image, (rw, rh))
        images.append(torch.from_numpy(canvas[..., ::-1].copy()).permute(2, 0, 1).float() / 255)
        r = gt[(gt[:, 0] == f) & (gt[:, 6] != 0) & (gt[:, 7] == 1) &
               (gt[:, 4] > 0) & (gt[:, 5] > 0)].copy()
        # Use exact rounded resize dimensions in each axis.
        xyxy = np.column_stack((r[:, 2], r[:, 3], r[:, 2] + r[:, 4], r[:, 3] + r[:, 5]))
        xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] * (rw / w) + left) / size
        xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] * (rh / h) + top) / size
        xyxy = np.clip(xyxy, 0, 1)
        keep = (xyxy[:, 2:] > xyxy[:, :2]).all(1)
        rows.append((r[keep], xyxy[keep]))
        provenance.append(dict(frame=f, path=str(path), sha256=digest(path)))
    old_r, old_b = rows[0]
    new_r, new_b = rows[1]
    current_by_id = {int(r[1]): i for i, r in enumerate(new_r)}
    pairs = [(i, current_by_id[int(r[1])]) for i, r in enumerate(old_r)
             if int(r[1]) in current_by_id and r[8] >= .3 and
             new_r[current_by_id[int(r[1])], 8] >= .3]
    if not pairs:
        raise ValueError('No supervised same-person motion pairs')
    oi, ni = np.asarray(pairs).T
    previous = old_b[oi]
    old_center = (previous[:, :2] + previous[:, 2:]) / 2
    new_center = (new_b[ni, :2] + new_b[ni, 2:]) / 2
    target = (new_center - old_center) / (previous[:, 2:] - previous[:, :2])
    batch_idx, boxes = [], []
    for i, (_, b) in enumerate(rows):
        boxes.append(np.column_stack(((b[:, :2] + b[:, 2:]) / 2, b[:, 2:] - b[:, :2])))
        batch_idx.extend([i] * len(b))
    batch = dict(img=torch.stack(images),
                 batch_idx=torch.tensor(batch_idx, dtype=torch.float32),
                 cls=torch.zeros((len(batch_idx), 1)),
                 bboxes=torch.tensor(np.concatenate(boxes), dtype=torch.float32),
                 previous_boxes=torch.tensor(previous, dtype=torch.float32),
                 dt_seconds=torch.full((len(pairs),), gap / fps),
                 target_displacement=torch.tensor(target, dtype=torch.float32))
    metadata = dict(scene=scene, frames=[frame, frame + gap], fps=fps,
                    size=size, motion_pairs=len(pairs), detection_labels=len(batch_idx),
                    images=provenance, gt_sha256=digest(folder / 'gt/gt.txt'),
                    training_previous_boxes='GT teacher forcing; inference must use past track boxes',
                    current_GT='Detection and motion targets only; not ROI / network input')
    return batch, metadata
