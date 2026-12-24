import json
import config as c
import numpy as np
import torch


def load():
    inventory = json.loads((c.OUT / 'cache_inventory.json').read_text())
    data = {'train': [], 'validation': []}
    for record in inventory['records']:
        path = c.OUT / record['path']
        assert c.digest(path) == record['sha256']
        with np.load(path) as z:
            batch = {k: torch.from_numpy(z[k].copy()).float() for k in ['visual', 'context', 'target']}
        data[record['partition']].append(batch)
    return data
