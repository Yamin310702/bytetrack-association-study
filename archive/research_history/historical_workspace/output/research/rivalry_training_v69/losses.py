import torch,numpy as np
from network import loss_rows
def group_loss(m,groups):
 k=max(r['pair'].shape[1] for r in groups);n=sum(r['pair'].shape[0] for r in groups);p=torch.zeros(n,k,18);q=torch.zeros(n,9);y=torch.full((n,k),-1,dtype=torch.long);mask=torch.zeros(n,k,dtype=torch.bool);amb=mask.clone();prior=torch.zeros(n,k);at=0;slices=[]
 for r in groups:
  nr,nc=r['mask'].shape;ss=slice(at,at+nr);p[ss,:nc]=torch.tensor(r['pair']);q[ss]=torch.tensor(r['query']);y[ss,:nc]=torch.tensor(r['labels'],dtype=torch.long);mask[ss,:nc]=torch.tensor(r['mask']);amb[ss,:nc]=torch.tensor(r['ambiguous']);prior[ss,:nc]=torch.tensor(r['prior']);slices.append((ss,nc,r));at+=nr
 pair,no,detail=m(p,q,True);valid=(y>=0).any(1);row=loss_rows(prior[valid]+pair[valid],no[valid],y[valid]).mean() if valid.any() else pair.sum()*0;reward=prior+pair-no[:,None];col=[]
 for ss,nc,r in slices:
  labels=torch.tensor(r['column_labels'],dtype=torch.long);sel=torch.tensor(r['column_valid']);logits=reward[ss,:nc][:,sel];known=labels[:,sel]>=0;pos=labels[:,sel]==1
  if sel.any():
   denominator=torch.logsumexp(torch.cat([logits.masked_fill(~known,-1e9),torch.zeros(1,int(sel.sum()))],0),0);numerator=torch.where(pos.any(0),torch.logsumexp(logits.masked_fill(~pos,-1e9),0),torch.zeros(int(sel.sum())));col.extend((denominator-numerator).unbind())
 column=torch.stack(col).mean() if col else pair.sum()*0;aa=amb&mask;ambiguity=torch.relu(detail['delta'][aa].abs()-.25).square().mean() if aa.any() else pair.sum()*0;known=(y>=0);anchor=detail['delta'][known].square().mean() if known.any() else pair.sum()*0
 return dict(row=row,column=column,ambiguity=ambiguity,anchor=anchor,row_count=int(valid.sum()),column_count=len(col),ambiguous_edges=int(aa.sum()))

def column_reference(logits,labels):
 known=labels>=0;pos=labels==1;den=torch.logsumexp(torch.cat([logits.masked_fill(~known,-1e9),torch.zeros(1,logits.shape[1])],0),0);num=torch.where(pos.any(0),torch.logsumexp(logits.masked_fill(~pos,-1e9),0),torch.zeros(logits.shape[1]));return (den-num).mean()
