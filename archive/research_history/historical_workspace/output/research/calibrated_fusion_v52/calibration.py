import torch,math,hashlib
from pathlib import Path
from torch import nn
from model import load as base_load,scorer
class Calibrated(nn.Module):
 def __init__(self,base,arm):
  super().__init__();assert arm in ['shared','separate'];self.base=base.eval().requires_grad_(False);self.arm=arm;self.log_temperature=nn.Parameter(torch.zeros(1 if arm=='shared' else 2));self.bias=nn.Parameter(torch.zeros(()))
 def temperatures(self):
  t=self.log_temperature.exp();return (t[0],t[0]) if self.arm=='shared' else (t[0],t[1])
 def combine(self,motion,appearance,alpha):
  tm,ta=self.temperatures();return alpha*(motion/tm)+(1-alpha)*(appearance/ta)+self.bias
 def forward(self,p,q,details=False):
  self.base.eval()
  with torch.no_grad():_,no,alpha,motion,appearance=self.base(p,q,True)
  s=self.combine(motion,appearance,alpha)
  return (s,no,alpha,motion,appearance) if details else (s,no)
 def project(self):
  with torch.no_grad():self.log_temperature.clamp_(math.log(.1),math.log(10.));self.bias.clamp_(-5,5)
 def values(self):
  m,a=self.temperatures();return dict(T_motion=float(m.detach()),T_appearance=float(a.detach()),bias=float(self.bias.detach()))
def load(path):
 d=torch.load(path,map_location='cpu',weights_only=False);assert hashlib.sha256(Path(d['base_path']).read_bytes()).hexdigest()==d['base_sha256'];base,_=base_load(d['base_path']);m=Calibrated(base,d['arm']);m.log_temperature.data.copy_(d['log_temperature']);m.bias.data.copy_(d['bias']);m.eval().requires_grad_(False);return m,d
