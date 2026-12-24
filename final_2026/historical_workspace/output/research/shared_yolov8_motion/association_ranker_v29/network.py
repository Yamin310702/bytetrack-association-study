import torch,json
from torch import nn
class RankMLP(nn.Module):
 def __init__(self,scaler):
  super().__init__();self.pair=nn.Sequential(nn.Linear(18,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1));self.query=nn.Sequential(nn.Linear(9,16),nn.ReLU(),nn.Linear(16,1))
  for layer in [self.pair[-1],self.query[-1]]:nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
  for name in ['pair_mean','pair_std','query_mean','query_std']:self.register_buffer(name,torch.tensor(scaler[name],dtype=torch.float32))
 def forward(self,p,q):
  p=((p-self.pair_mean)/self.pair_std).clamp(-10,10);q=((q-self.query_mean)/self.query_std).clamp(-10,10);return self.pair(p).squeeze(-1),self.query(q).squeeze(-1)
def loss_rows(pair,no,labels):
 known=labels>=0;pos=labels==1;assert known.any(1).all();den=torch.logsumexp(torch.cat([pair.masked_fill(~known,-1e9),no[:,None]],1),1);num=torch.where(pos.any(1),torch.logsumexp(pair.masked_fill(~pos,-1e9),1),no);return den-num
def load(path):
 r=torch.load(path,map_location='cpu',weights_only=False);m=RankMLP(r['scaler']);m.load_state_dict(r['state_dict']);m.eval().requires_grad_(False);return m,r
def scorer(m):
 def predict(p,q):
  with torch.no_grad():a,b=m(torch.from_numpy(p),torch.from_numpy(q));return a.numpy(),b.numpy()
 return predict
