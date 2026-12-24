import common as c
import torch
from torch import nn
from torch.nn import functional as F
shared=c.module('v58_shared_base',c.SHARED/'model.py')
class Model(shared.SharedMotionModel):
 def __init__(self,arm):
  super().__init__();warm=torch.load(c.WARM,map_location='cpu',weights_only=False);self.detector.load_state_dict({k[len('detector.'):]:v for k,v in warm['state_dict'].items() if k.startswith('detector.')},strict=True);self.motion_head.requires_grad_(False);self.arm=arm;self.detector.requires_grad_(False)
  if arm!='frozen':
   for i in [15,18,21,22]:self.detector.model[i].requires_grad_(True)
  self.detector.model[-1].dfl.requires_grad_(False);self.identity_norm=nn.LayerNorm(128);self.identity_head=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Linear(64,16),nn.ReLU(),nn.Linear(16,1));nn.init.zeros_(self.identity_head[-1].weight);nn.init.zeros_(self.identity_head[-1].bias)
 def head_parameters(self):return list(self.identity_norm.parameters())+list(self.identity_head.parameters())
 def forward(self,b):
  raw=self.detector(b['img']);p3=self.features[0];a=shared.sample_regions(p3[:1],torch.zeros(len(b['source_boxes']),dtype=torch.long),b['source_boxes']).reshape(-1,64,3,3).mean((-1,-2));z=shared.sample_regions(p3[1:],torch.zeros(len(b['candidate_boxes']),dtype=torch.long),b['candidate_boxes']).reshape(-1,64,3,3).mean((-1,-2));a=F.normalize(a,dim=1);z=F.normalize(z,dim=1)
  if self.arm=='det_only':a=a.detach();z=z.detach()
  logits=self.identity_head(self.identity_norm(torch.cat([(a-z).abs(),a*z],-1))).squeeze(-1);return raw,logits
 def loss(self,b,posweight):
  raw,logits=self(b);d,_=self.detector.loss(b,preds=raw);det=d.sum()/len(b['img']);identity=F.binary_cross_entropy_with_logits(logits,b['labels'],pos_weight=posweight);return det+identity,det,identity,logits
def load(path):
 r=torch.load(path,map_location='cpu',weights_only=False);m=Model(r['arm']);m.load_state_dict(r['state_dict']);m.eval().requires_grad_(False);return m,r
