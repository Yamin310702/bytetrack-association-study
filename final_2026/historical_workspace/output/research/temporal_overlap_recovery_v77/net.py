import torch,numpy as np
from torch import nn
class ContextMLP(nn.Module):
 def __init__(self,mean,std):
  super().__init__();self.net=nn.Sequential(nn.Linear(len(mean),32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,2));nn.init.zeros_(self.net[-1].weight);self.net[-1].bias.data.copy_(torch.tensor([-4.,0.]));self.register_buffer('mean',torch.tensor(mean,dtype=torch.float32));self.register_buffer('std',torch.tensor(std,dtype=torch.float32))
 def forward(self,x):return self.net(((x-self.mean)/self.std).clamp(-10,10))
def load(path):
 d=torch.load(path,map_location='cpu',weights_only=False);m=ContextMLP(d['mean'],d['std']);m.load_state_dict(d['state_dict']);m.eval().requires_grad_(False);return m,d
