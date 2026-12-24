"""Own shared detection/motion/identity network; no frozen feature cache training."""
import config_id as c
import torch
from torch import nn
from torch.nn import functional as F
from model import sample_regions

class Unified(c.prior.JointModel):
    def __init__(self,mean=None,std=None):
        super().__init__(mean,std)
        self.identity_norm=nn.LayerNorm(128)
        self.identity_head=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Linear(64,16),nn.ReLU(),nn.Linear(16,1))
        nn.init.zeros_(self.identity_head[-1].weight);nn.init.zeros_(self.identity_head[-1].bias)
    def identity_parameters(self):return list(self.identity_norm.parameters())+list(self.identity_head.parameters())
    @staticmethod
    def descriptors(p3,boxes,indices=None):
        if indices is None:indices=torch.zeros(len(boxes),dtype=torch.long,device=boxes.device)
        v=sample_regions(p3,indices,boxes).reshape(-1,64,3,3).mean((-1,-2))
        return F.normalize(v,dim=1,eps=1e-8)
    def identity_logits(self,a,b):
        v=torch.cat(((a-b).abs(),a*b),-1)
        return self.identity_head(self.identity_norm(v)).squeeze(-1)
    def identity_forward(self,b):
        raw=self.detector(b['img']);p3=self.features[0]
        a=self.descriptors(p3[:1],b['source_boxes']);z=self.descriptors(p3[1:],b['candidate_boxes'])
        return dict(detection=raw,logits=self.identity_logits(a,z))
    def detection_loss(self,b,raw):
        loss,_=self.detector.loss(b,preds=raw)
        return loss.sum()/len(b['img'])

def load(path):
    saved=torch.load(path,map_location='cpu',weights_only=False);m=Unified();m.load_state_dict(saved['state_dict'],strict=True)
    return m,saved
