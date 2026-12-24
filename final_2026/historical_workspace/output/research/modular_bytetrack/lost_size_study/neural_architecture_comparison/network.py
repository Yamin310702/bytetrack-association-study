"""Own 51 -> 32 -> 16 -> 1 association MLP; PyTorch training/inference."""
import numpy as np
import torch
from torch import nn
from learned_features import HISTORY


class PairMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(16+HISTORY*6+HISTORY,32),nn.ReLU(),
                               nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
    def forward(self,base,history,lengths):
        mask=(torch.arange(HISTORY,device=history.device)[None]<lengths[:,None]).float()
        return self.net(torch.cat([base,history.flatten(1),mask],1)).squeeze(1)


def fit_scaler(base,history,lengths):
    valid=history[np.arange(HISTORY)[None]<lengths[:,None]]
    return dict(base_mean=base.mean(0),base_std=np.maximum(base.std(0),.05),
                history_mean=valid.mean(0),history_std=np.maximum(valid.std(0),.05))


def transform(base,history,lengths,scaler):
    b=np.clip((base-scaler['base_mean'])/scaler['base_std'],-10,10).astype(np.float32)
    h=np.clip((history-scaler['history_mean'])/scaler['history_std'],-10,10).astype(np.float32)
    h[~(np.arange(HISTORY)[None]<lengths[:,None])]=0
    return torch.from_numpy(b),torch.from_numpy(h),torch.from_numpy(lengths.astype(np.int64))


def make_scorer(model,scaler):
    model.eval()
    def score(base,history,lengths,metadata):
        with torch.inference_mode():return torch.sigmoid(model(*transform(base,history,lengths,scaler))).numpy().copy()
    return score
