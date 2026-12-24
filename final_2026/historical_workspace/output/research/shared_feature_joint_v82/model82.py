import bootstrap82 as b
import torch
from torch import nn
from torch.nn import functional as F
shared=b.module('v82_shared_base',b.SHARED/'model.py')
class JointMotion(shared.SharedMotionModel):
 def __init__(self,arm):
  super().__init__();p=b.verify();ck=torch.load(p['initial_detector'],map_location='cpu',weights_only=False);det={k[len('detector.'):]:v for k,v in ck['state_dict'].items() if k.startswith('detector.')};self.detector.load_state_dict(det,strict=True);self.arm=arm;self.detector.requires_grad_(False)
  if arm=='joint_motion':
   for i in p['trainable_YOLO_layers']:self.detector.model[i].requires_grad_(True)
  self.detector.model[-1].dfl.requires_grad_(False);self.visual_norm=nn.LayerNorm(192);self.motion_head=nn.Sequential(nn.Linear(197,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,2));nn.init.zeros_(self.motion_head[-1].weight);nn.init.zeros_(self.motion_head[-1].bias)
 def head_parameters(self):return list(self.visual_norm.parameters())+list(self.motion_head.parameters())
 def motion_from_p3(self,previous_p3,current_p3,previous_boxes,dt_seconds,previous_indices=None):
  wh=(previous_boxes[:,2:]-previous_boxes[:,:2]).clamp_min(1e-6);ctr=(previous_boxes[:,2:]+previous_boxes[:,:2])/2;region=torch.cat((ctr-wh,ctr+wh),1);zero=torch.zeros(len(previous_boxes),dtype=torch.long,device=previous_boxes.device);old=shared.sample_regions(previous_p3,zero if previous_indices is None else previous_indices,region).reshape(-1,64,3,3).mean((-1,-2));new=shared.sample_regions(current_p3,zero,region).reshape(-1,64,3,3).mean((-1,-2));old=F.normalize(old,dim=1);new=F.normalize(new,dim=1);visual=self.visual_norm(torch.cat((old,new,new-old),1));geom=torch.cat((ctr,wh,dt_seconds[:,None]),1);return 2*torch.tanh(self.motion_head(torch.cat((visual,geom),1)))

def load(path):
 d=torch.load(path,map_location='cpu',weights_only=False);m=JointMotion(d['arm']);m.load_state_dict(d['state_dict']);m.eval().requires_grad_(False);return m,d
