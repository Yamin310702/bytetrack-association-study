import torch,numpy as np
from net88 import JointNet,tensors
def bounded_increment(prior,raw,scale,kappa):
 if isinstance(prior,torch.Tensor):return kappa*torch.minimum(prior.abs(),torch.full_like(prior,scale))*torch.tanh(.25*raw/scale)
 return kappa*np.minimum(np.abs(prior),scale)*np.tanh(.25*raw/scale)
class ProtectedNet(JointNet):
 def __init__(self,pretrained,mean,std,variant,scale,kappa=.75):
  super().__init__(pretrained,mean,std);self.variant=variant;self.scale=float(scale);self.kappa=float(kappa)
 def forward(self,**x):
  o=super().forward(**x);raw=o['residual'];inc=bounded_increment(x['base_reward'],raw,self.scale,self.kappa) if self.variant!='loss_only' else .25*raw;o.update(raw_residual=raw,increment=inc,scores=x['base_reward']+inc);return o
def load(path,pretrained):
 d=torch.load(path,map_location='cpu',weights_only=False);m=ProtectedNet(pretrained,d['mean'],d['std'],d['variant'],d['scale'],d['kappa']);m.load_state_dict(d['state_dict']);m.eval().requires_grad_(False);return m,d
