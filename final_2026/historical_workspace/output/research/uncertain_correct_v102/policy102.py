"""Preserve all current-stage accepted pairs; only add confident leftover matches."""
import numpy as np
from features import assign

def reserve(reward,allowed,evidence,cutoff):
 fixed=list(assign(reward,allowed));out=reward.copy();mask=np.zeros_like(allowed,bool);usedr={i for i,j in fixed};usedc={j for i,j in fixed}
 if cutoff<1:
  logit=np.log(cutoff/(1-cutoff));mask=allowed&(evidence>=logit)
  for i in usedr:mask[i,:]=False
  for j in usedc:mask[:,j]=False
  out=evidence-logit+1e-6
 for i,j in fixed:mask[i,j]=True;out[i,j]=max(float(reward[i,j]),1.)
 pairs=list(assign(out,mask));assert set(fixed).issubset(set(pairs));assert all(allowed[i,j] for i,j in pairs)
 return out,mask,dict(base_pairs=len(fixed),extra_pairs=len(pairs)-len(fixed),base_preserved=True)
