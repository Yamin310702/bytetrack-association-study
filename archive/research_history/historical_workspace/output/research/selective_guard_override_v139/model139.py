import torch
from torch import nn
class Override(nn.Module):
 def __init__(self,norm):
  super().__init__();self.register_buffer('mean',torch.tensor(norm[0],dtype=torch.float32));self.register_buffer('std',torch.tensor(norm[1],dtype=torch.float32));self.net=nn.Sequential(nn.Linear(72,16),nn.ReLU(),nn.Linear(16,1));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,x):return self.net(((x-self.mean)/self.std).clamp(-8,8)).squeeze(-1)
def load(path):
 d=torch.load(path,map_location='cpu',weights_only=False);m=Override(d['norm']);m.load_state_dict(d['state_dict']);m.eval().requires_grad_(False);return m,d

