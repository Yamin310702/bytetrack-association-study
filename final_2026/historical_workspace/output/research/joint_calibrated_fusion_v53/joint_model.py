import math,torch
from torch import nn
from model import Fusion,scorer
from calibration import load as calibration_load
class JointFusion(nn.Module):
 def __init__(self,base,log_temperature,bias,train_heads=False):
  super().__init__();self.base=base;self.base.requires_grad_(train_heads);self.log_temperature=nn.Parameter(log_temperature.detach().clone());self.bias=nn.Parameter(bias.detach().clone());assert len(self.log_temperature)==2
 def forward(self,p,q,details=False):
  # No no_grad block: trainable neural heads retain their gradient graph.
  _,no,alpha,motion,appearance=self.base(p,q,True);tm,ta=self.log_temperature.exp();s=alpha*(motion/tm)+(1-alpha)*(appearance/ta)+self.bias
  return (s,no,alpha,motion,appearance) if details else (s,no)
 def project(self):
  with torch.no_grad():self.log_temperature.clamp_(math.log(.1),math.log(10));self.bias.clamp_(-5,5)
 def values(self):
  tm,ta=self.log_temperature.exp();return dict(T_motion=float(tm.detach()),T_appearance=float(ta.detach()),bias=float(self.bias.detach()))
def initialize(path,train_heads):
 m,meta=calibration_load(path);return JointFusion(m.base,m.log_temperature,m.bias,train_heads),meta

def load(path):
 d=torch.load(path,map_location='cpu',weights_only=False);base=Fusion(d['scaler'],True);m=JointFusion(base,torch.zeros(2),torch.zeros(()),False);m.load_state_dict(d['state_dict']);m.eval().requires_grad_(False);return m,d
