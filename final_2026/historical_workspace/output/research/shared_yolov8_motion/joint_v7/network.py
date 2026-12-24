"""Own compact temporal head with trainable shared detector features."""
import setup as s
from torch import nn
import torch
from small_model import pool_visual

class JointModel(s.prior.LargeResidual):
    def __init__(self,mean=None,std=None):
        super().__init__(mean,std)
        self.visual_norm=nn.LayerNorm(192)
        self.residual_head=nn.Sequential(nn.Linear(210,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,2))
        nn.init.zeros_(self.residual_head[-1].weight);nn.init.zeros_(self.residual_head[-1].bias)
        self.detector.requires_grad_(True)
        self.detector.model[-1].dfl.requires_grad_(False)

    def from_visual(self,visual,context):
        context=((context-self.context_mean)/self.context_std).clamp(-10,10)
        return .25*torch.tanh(self.residual_head(torch.cat((self.visual_norm(visual),context),1)))

    def correction(self,old_p3,current_p3,old_boxes,kf_boxes,context,previous_indices=None):
        visual=super().visual_features(old_p3,current_p3,old_boxes,kf_boxes,context,previous_indices)
        return self.from_visual(pool_visual(visual),context)

    def parameter_groups(self):
        layers=list(self.detector.model)
        return dict(backbone=list(nn.Sequential(*layers[:10]).parameters()),
                    neck=list(nn.Sequential(*layers[10:-1]).parameters()),
                    detection_head=list(layers[-1].parameters()),motion_head=self.head_parameters())

def load(path):
    saved=torch.load(path,map_location='cpu',weights_only=False)
    m=JointModel();m.load_state_dict(saved['state_dict'],strict=True)
    return m,saved
