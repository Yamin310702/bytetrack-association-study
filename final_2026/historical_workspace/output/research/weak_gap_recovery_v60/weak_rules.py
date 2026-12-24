import numpy as np
def weak_mask(reward,allowed,modelmask,pair,mode):
 available=allowed&modelmask;keep=available.copy();details=[]
 for i,j in zip(*np.nonzero(available)):
  row=[float(reward[i,k]) for k in np.flatnonzero(available[i]) if k!=j];col=[float(reward[k,j]) for k in np.flatnonzero(available[:,j]) if k!=i];w=float(reward[i,j]);rm=w-max([0.]+row);cm=w-max([0.]+col);ema=float(pair[i,j,0]);last=float(pair[i,j,1]);ok=w>0
  if mode in ['safe','safe_chain']:ok=ok and ema>=.8 and last>=.8 and rm>=.2 and cm>=.2
  keep[i,j]=ok;details.append(dict(row=int(i),column=int(j),reward=w,row_margin=rm,column_margin=cm,EMA_cosine=ema,last_high_cosine=last,rule_allowed=bool(ok)))
 return keep,details
