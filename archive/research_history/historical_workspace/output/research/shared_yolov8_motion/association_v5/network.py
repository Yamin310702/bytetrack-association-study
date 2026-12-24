"""Learn pair compatibility and no-match scores; not calibrated binary probabilities."""
import protocol as p
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class AssociationNet(nn.Module):
    def __init__(self, kind='geometry', scaler=None):
        super().__init__()
        self.kind = kind
        self.projection = nn.Linear(64, 16) if kind == 'visual_pair' else None
        width = 47 if kind == 'visual_pair' else 15
        self.pair_head = nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
        self.none_head = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 1))
        for layer in [self.pair_head[-1], self.none_head[-1]]:
            nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
        for name, count, default in [('p_mean', 15, 0.), ('p_std', 15, 1.), ('q_mean', 8, 0.), ('q_std', 8, 1.)]:
            self.register_buffer(name, torch.full((count,), default) if scaler is None else torch.tensor(scaler[name]).float())

    def forward(self, pair, query, source, candidates):
        normalized = ((pair - self.p_mean) / self.p_std).clamp(-10, 10)
        q = ((query - self.q_mean) / self.q_std).clamp(-10, 10)
        if self.projection is not None:
            old = F.normalize(self.projection(source), dim=-1)[:, None]
            new = F.normalize(self.projection(candidates), dim=-1)
            normalized = torch.cat((normalized, (old - new).abs(), old * new), -1)
        return self.pair_head(normalized).squeeze(-1), self.none_head(q).squeeze(-1)

    def scorer(self):
        self.eval()
        def score(inputs):
            pair = torch.from_numpy(inputs['pair']).float()
            query = torch.from_numpy(inputs['query']).float()
            old = torch.from_numpy(inputs['source_vectors']).float()
            new = torch.from_numpy(inputs['candidate_vectors']).float()[None].expand(len(pair), -1, -1)
            with torch.no_grad():
                a, b = self(pair, query, old, new)
            return a.numpy().copy(), b.numpy().copy()
        return score


def listwise(pair_logits, none_logits, labels):
    known, positive = labels >= 0, labels == 1
    assert known.any(1).all()
    denominator = torch.logsumexp(torch.cat((pair_logits.masked_fill(~known, -1e9), none_logits[:, None]), 1), 1)
    numerator = torch.where(positive.any(1), torch.logsumexp(pair_logits.masked_fill(~positive, -1e9), 1), none_logits)
    return denominator - numerator


def batch(groups):
    maximum = max(len(g['labels']) for g in groups)
    pair = np.zeros((len(groups), maximum, 15), np.float32)
    destinations = np.zeros((len(groups), maximum, 64), np.float32)
    labels = np.full((len(groups), maximum), -2, np.int64)
    for i, g in enumerate(groups):
        n = len(g['labels'])
        pair[i, :n] = g['pair']; destinations[i, :n] = g['candidate_vectors']; labels[i, :n] = g['labels']
    return (torch.from_numpy(pair), torch.tensor([g['query'] for g in groups]).float(),
            torch.tensor([g['source_vector'] for g in groups]).float(), torch.from_numpy(destinations), torch.from_numpy(labels))


def loss(model, groups):
    pair, query, source, destinations, labels = batch(groups)
    delta, none = model(pair, query, source, destinations)
    return listwise(pair[:, :, 0] - .1 + delta, none, labels)


def fit_scaler(groups):
    pair = np.concatenate([np.asarray(g['pair'], np.float32) for g in groups])
    query = np.asarray([g['query'] for g in groups], np.float32)
    return dict(p_mean=pair.mean(0).tolist(), p_std=np.maximum(pair.std(0), .05).tolist(),
                q_mean=query.mean(0).tolist(), q_std=np.maximum(query.std(0), .05).tolist())
