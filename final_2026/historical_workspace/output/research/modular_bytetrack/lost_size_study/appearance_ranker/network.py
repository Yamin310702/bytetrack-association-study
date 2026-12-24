"""Own residual candidate MLP and learned no-match head; masked listwise supervision."""
import numpy as np
import torch
from torch import nn

class RankMLP(nn.Module):
 def __init__(self):
  super().__init__();self.pair=nn.Sequential(nn.Linear(18,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1));self.query=nn.Sequential(nn.Linear(9,16),nn.ReLU(),nn.Linear(16,1))
  for layer in [self.pair[-1],self.query[-1]]:nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
 def forward(self,pair,query):return self.pair(pair).squeeze(-1),self.query(query).squeeze(-1)

def fit_scaler(pairs,query):return dict(pair_mean=pairs.mean(0),pair_std=np.maximum(pairs.std(0),.05),query_mean=query.mean(0),query_std=np.maximum(query.std(0),.05))
def normalize(p,q,s):return np.clip((p-s['pair_mean'])/s['pair_std'],-10,10).astype(np.float32),np.clip((q-s['query_mean'])/s['query_std'],-10,10).astype(np.float32)
def scorer(model,scaler):
 model.eval()
 def predict(p,q):
  pp,qq=normalize(p,q,scaler)
  with torch.inference_mode():dp,dq=model(torch.from_numpy(pp),torch.from_numpy(qq));return dp.numpy().copy(),dq.numpy().copy()
 return predict

def listwise_losses(pair_logits,no_match_logits,labels):
 known=labels>=0;positive=labels==1;has_positive=positive.any(1)
 assert (known.any(1)).all()
 denominator=torch.logsumexp(torch.cat([pair_logits.masked_fill(~known,-1e9),no_match_logits[:,None]],1),1)
 numerator=torch.where(has_positive,torch.logsumexp(pair_logits.masked_fill(~positive,-1e9),1),no_match_logits)
 return denominator-numerator
