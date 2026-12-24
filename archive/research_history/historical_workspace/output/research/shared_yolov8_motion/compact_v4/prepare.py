"""Cache actual frozen visual features; preserve v3 inputs and hashes."""
import json
import config as c
from small_model import pool_visual
import torch
import numpy as np


def main():
    c.freeze()
    assert not (c.OUT / 'cache_inventory.json').exists(), 'Feature preparation already complete'
    torch.set_num_threads(4)
    inventory = c.source_data.inventory()
    model = c.LargeResidual().eval().requires_grad_(False)
    records = []
    with torch.no_grad():
        for index, source in enumerate(inventory['records'], 1):
            source_path = c.V3 / 'results' / source['path']
            assert c.digest(source_path) == source['sha256']
            batch = c.source_data.load(source['path'])
            model.detector(batch['img'])
            p3 = model.features[0]
            visual = model.visual_features(p3[:1], p3[1:], batch['previous_boxes'], batch['kf_boxes'], batch['context'])
            visual = pool_visual(visual)
            path = c.OUT / 'features' / (source_path.stem + '.npz')
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, visual=visual.numpy(), context=batch['context'].numpy(), target=batch['target'].numpy())
            records.append(dict(partition=source['partition'], scene=source['scene'], gap=source['gap'],
                                objects=source['objects'], path=str(path.relative_to(c.OUT)),
                                sha256=c.digest(path), source_pair_sha256=source['sha256']))
            if index % 80 == 0:
                print('Cached frozen features', index, '/', len(inventory['records']), flush=True)
    c.save(c.OUT / 'cache_inventory.json', dict(records=records, totals=inventory['totals'],
           source_inventory_sha256=c.digest(c.V3 / 'results/data_inventory.json'),
           frozen_encoder_sha256=c.digest(c.WARM), current_GT_visual_ROI=False,
           visual_pool='1728 -> [3,64,3,3] -> spatial means ->192', data_changed=False))
    print('Feature preparation PASS', inventory['totals'], flush=True)


if __name__ == '__main__':
    main()
