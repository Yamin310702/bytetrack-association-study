import torch,numpy as np
from torch import nn
class RecoveryMLP(nn.Module):
 def __init__(self,mean,std):
  super().__init__();self.net=nn.Sequential(nn.Linear(30,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,2));nn.init.zeros_(self.net[-1].weight);self.net[-1].bias.data.copy_(torch.tensor([-4.,0.]));self.register_buffer('mean',torch.tensor(mean,dtype=torch.float32));self.register_buffer('std',torch.tensor(std,dtype=torch.float32))
 def forward(self,x):return self.net(((x-self.mean)/self.std).clamp(-10,10))
def choose(m,rows,anti=True):
 if not rows:return []
 with torch.no_grad():logits=m(torch.tensor(np.stack([r['features'] for r in rows])));sig=logits.sigmoid();valid=(sig[:,0]>=.8)&((sig[:,1]<=.2) if anti else torch.ones(len(rows),dtype=torch.bool));score=logits[:,0]-logits[:,1] if anti else logits[:,0];score[~valid]=-torch.inf
 if not valid.any():return []
 i=int(score.argmax());return [(rows[i]['track_id'],rows[i]['det_index'])]
def load(path):
 d=torch.load(path,map_location='cpu',weights_only=False);m=RecoveryMLP(d['mean'],d['std']);m.load_state_dict(d['state_dict']);m.eval().requires_grad_(False);return m,d
