"""Small independently trainable position predictor; no detector or KF inputs."""
import torch
from torch import nn
class PositionMLP(nn.Module):
    def __init__(self,mean,std):
        super().__init__();self.register_buffer('mean',torch.as_tensor(mean,dtype=torch.float32));self.register_buffer('std',torch.as_tensor(std,dtype=torch.float32));self.net=nn.Sequential(nn.Linear(16,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU(),nn.Linear(32,2))
    def forward(self,x):return x[:,15:16]*self.net(((x-self.mean)/self.std).clamp(-10,10))

def load(path):
    saved=torch.load(path,map_location='cpu',weights_only=False);assert saved['output_rule']=='raw_horizon_times_velocity';m=PositionMLP(saved['mean'],saved['std']);m.load_state_dict(saved['state_dict'],strict=True);return m,saved
