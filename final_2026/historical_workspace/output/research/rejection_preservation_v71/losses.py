import common as c
import torch,numpy as np
from network import loss_rows
group_loss=c.module('v71_original_group_losses',c.V69/'losses.py').group_loss
def rejection_hinge(student,teacher,known,unknown,margin=.05):
 target=torch.minimum(teacher,torch.full_like(teacher,-margin));weights=known.float()+.25*unknown.float();den=weights.sum();return (torch.relu(student-target).square()*weights).sum()/den if den>0 else student.sum()*0
def reject_loss(m,groups):
 k=max(r['pair'].shape[1] for r in groups);n=sum(r['pair'].shape[0] for r in groups);p=torch.zeros(n,k,18);q=torch.zeros(n,9);prior=torch.zeros(n,k);teacher=torch.zeros(n,k);y=torch.full((n,k),-1,dtype=torch.long);known=torch.zeros(n,k,dtype=torch.bool);unknown=known.clone();at=0
 for r in groups:
  nr,nc=r['mask'].shape;sl=slice(at,at+nr);p[sl,:nc]=torch.tensor(r['pair']);q[sl]=torch.tensor(r['query']);prior[sl,:nc]=torch.tensor(r['prior']);teacher[sl,:nc]=torch.tensor(r['teacher_reward']);y[sl,:nc]=torch.tensor(r['labels'],dtype=torch.long);known[sl,:nc]=torch.tensor(r['known_negative']);unknown[sl,:nc]=torch.tensor(r['unknown']);at+=nr
 pair,no,dd=m(p,q,True);reward=prior+pair-no[:,None];valid=(y>=0).any(1);row=loss_rows(prior[valid]+pair[valid],no[valid],y[valid]).mean() if valid.any() else pair.sum()*0;keep=rejection_hinge(reward,teacher,known,unknown);protected=known|unknown;flip=(reward>1e-5)&protected;raw=(reward>0)&protected;labelled=y>=0;anchor=dd['delta'][labelled].square().mean() if labelled.any() else pair.sum()*0
 return dict(row=row,row_count=int(valid.sum()),preserve=keep,anchor=anchor,known_negative=int(known.sum()),unknown=int(unknown.sum()),protected=int(protected.sum()),known_flips=int((flip&known).sum()),unknown_flips=int((flip&unknown).sum()),flips=int(flip.sum()),raw_flips=int(raw.sum()))
