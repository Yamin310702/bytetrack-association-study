import torch
from train90 import targets
from train88 import losses as original_losses

def ranking(o,x,t):
 valid=x['allowed']&x['candidate_mask'];chosen=t['protect']&valid
 rivals=valid&(t['y']!=1)
 mask=chosen[:,:,None]&rivals[:,None,:]
 prior=x['base_reward'];z=o['scores'];pg=prior[:,:,None]-prior[:,None,:];zg=z[:,:,None]-z[:,None,:]
 erosion=torch.relu(pg-zg);keep=erosion[mask].square().mean() if mask.any() else z.sum()*0
 return keep,mask,pg,zg

def losses(o,x,t):
 total,v=original_losses(o,x,t);keep,mask,pg,zg=ranking(o,x,t);v.update(rank=keep,rank_pairs=int(mask.sum()),rank_margin_erosions=int(((zg<pg-1e-6)&mask).sum()),rank_positive_to_negative_reversals=int(((pg>0)&(zg<=0)&mask).sum()))
 return total+keep,v

def assess(m,x,t):
 m.eval()
 with torch.no_grad():
  o=m(**x);_,v=losses(o,x,t);mask=t['protect'];v.update(protected_pairs=int(mask.sum()),protected_positive_to_nonpositive=int(((o['scores']<=0)&mask).sum()))
 return {k:float(vv) for k,vv in v.items()}
