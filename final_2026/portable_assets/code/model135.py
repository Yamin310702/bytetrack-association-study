# Historical plan / CLI removed for portable inference.
import torch
from torch import nn
from model129 import Safety
class Separated(Safety):
 def __init__(self,norm,use_person=True):
  super().__init__(norm);self.use_person=use_person;self.person=nn.Sequential(nn.Linear(64,16),nn.ReLU(),nn.Linear(16,1));nn.init.zeros_(self.person[-1].weight);nn.init.zeros_(self.person[-1].bias)
 def identity_logit(self,x):return self.person(((x-self.cm)/self.cs).clamp(-8,8)).squeeze(-1)
 def continuity_logit(self,x,s):return super().forward(x,s)
 def forward(self,x,s):
  z=self.continuity_logit(x,s)
  return z-self.identity_logit(x).tanh().detach() if self.use_person else z
def load(path):
 d=torch.load(path,map_location='cpu',weights_only=False);m=Separated(d['norm'],d['mode']=='split_targets');m.load_state_dict(d['state_dict']);m.eval().requires_grad_(False);return m,d

