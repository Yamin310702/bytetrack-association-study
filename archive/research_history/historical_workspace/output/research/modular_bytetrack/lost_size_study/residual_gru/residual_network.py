"""Zero-initialized bounded GRU residual head, not an association veto."""
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from residual_features import HISTORY,LIMITS


class ResidualGRU(nn.Module):
    def __init__(self):
        super().__init__();self.gru=nn.GRU(6,16,batch_first=True)
        self.head=nn.Sequential(nn.Linear(29,32),nn.ReLU(),nn.Linear(32,4))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
        self.register_buffer('limits',torch.tensor(LIMITS))
    def forward(self,base,history,lengths):
        _,state=self.gru(pack_padded_sequence(history,lengths.cpu(),batch_first=True,enforce_sorted=False))
        return torch.tanh(self.head(torch.cat([base,state[-1]],1)))*self.limits


def fit_scaler(base,hist,lengths):
    valid=hist[np.arange(HISTORY)[None]<lengths[:,None]]
    return dict(base_mean=base.mean(0),base_std=np.maximum(base.std(0),.05),
        history_mean=valid.mean(0),history_std=np.maximum(valid.std(0),.05))


def transform(base,hist,lengths,scaler):
    b=np.clip((base-scaler['base_mean'])/scaler['base_std'],-10,10).astype(np.float32)
    h=np.clip((hist-scaler['history_mean'])/scaler['history_std'],-10,10).astype(np.float32)
    h[~(np.arange(HISTORY)[None]<lengths[:,None])]=0
    return torch.from_numpy(b),torch.from_numpy(h),torch.from_numpy(lengths.astype(np.int64))


def predictor(model,scaler):
    model.eval()
    def predict(base,hist,lengths):
        with torch.inference_mode():return model(*transform(base,hist,lengths,scaler)).numpy().copy()
    return predict
