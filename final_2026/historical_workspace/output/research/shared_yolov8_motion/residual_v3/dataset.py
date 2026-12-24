from functools import lru_cache
import json
import settings as s
import numpy as np
import torch


def inventory():
    return json.loads((s.OUT / 'data_inventory.json').read_text())


@lru_cache(maxsize=32)
def load(relative_path):
    with np.load(s.OUT / relative_path) as data:
        batch = {k: torch.from_numpy(data[k].copy()).float() for k in
                 ['img', 'batch_idx', 'cls', 'bboxes', 'previous_boxes', 'kf_boxes', 'context', 'target']}
    batch['img'] /= 255
    return batch


def records(partition):
    return [r for r in inventory()['records'] if r['partition'] == partition]


def cache_visual(model):
    cached = {}
    model.eval()
    with torch.no_grad():
        for r in inventory()['records']:
            b = load(r['path'])
            model.detector(b['img'])
            p3 = model.features[0]
            visual = model.visual_features(p3[:1], p3[1:], b['previous_boxes'], b['kf_boxes'], b['context'])
            cached[r['path']] = dict(visual=visual.detach().clone(), context=b['context'], target=b['target'])
    return cached
