import torch
from torch import nn
from torch.nn import functional as F

class Matcher(nn.Module):
    def __init__(self):
        super().__init__();self.pair=nn.Sequential(nn.LayerNorm(136),nn.Linear(136,32),nn.ReLU(),nn.Linear(32,1));self.hold=nn.Sequential(nn.LayerNorm(8),nn.Linear(8,16),nn.ReLU(),nn.Linear(16,1))
        for layer in [self.pair[-1],self.hold[-1]]:nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
    def forward(self,pair,query,base):return torch.cat((base+self.pair(pair).squeeze(-1),self.hold(query).reshape(1)))

def categorical_loss(logits,targets):return -torch.logsumexp(F.log_softmax(logits,dim=0)[targets.bool()],dim=0)
def entropy(logits):
    p=logits.softmax(0);return -(p*logits.log_softmax(0)).sum()
