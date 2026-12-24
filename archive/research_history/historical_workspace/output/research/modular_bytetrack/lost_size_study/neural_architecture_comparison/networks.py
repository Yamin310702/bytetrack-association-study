"""Four own small association scorers sharing identical current/history inputs."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence
from network import PairMLP,fit_scaler,transform,make_scorer


class RecurrentScorer(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.encoder=(nn.GRU if kind=='gru' else nn.LSTM)(6,16,num_layers=1,batch_first=True,bidirectional=False)
        self.head=nn.Sequential(nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))

    def forward(self,base,history,lengths):
        packed=pack_padded_sequence(history,lengths.cpu(),batch_first=True,enforce_sorted=False)
        _,state=self.encoder(packed)
        hidden=state if self.kind=='gru' else state[0]
        return self.head(torch.cat([base,hidden[-1]],1)).squeeze(1)


class CausalTemporalCNN(nn.Module):
    """Two left-padded causal Conv1d layers; last VALID history state is read."""
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv1d(6,16,kernel_size=3,dilation=1,padding=0)
        self.conv2=nn.Conv1d(16,16,kernel_size=3,dilation=2,padding=0)
        self.head=nn.Sequential(nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))

    def encode(self,history):
        x=history.transpose(1,2)
        x=F.relu(self.conv1(F.pad(x,(2,0))))
        return F.relu(self.conv2(F.pad(x,(4,0)))).transpose(1,2)

    def forward(self,base,history,lengths):
        sequence=self.encode(history)
        last=sequence[torch.arange(len(history),device=history.device),lengths.to(history.device)-1]
        return self.head(torch.cat([base,last],1)).squeeze(1)


KINDS=('mlp','gru','lstm','tcn')


def create_model(kind):
    if kind=='mlp':return PairMLP()
    if kind in ('gru','lstm'):return RecurrentScorer(kind)
    if kind=='tcn':return CausalTemporalCNN()
    raise ValueError(kind)
