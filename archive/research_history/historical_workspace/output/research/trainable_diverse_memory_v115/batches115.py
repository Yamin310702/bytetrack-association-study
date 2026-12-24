import numpy as np,torch
class Batches:
 def __init__(self,vectors,owners,frames,starts,rows,seed):
  self.vectors=vectors;self.owners=owners;self.frames=frames;self.starts=starts;self.rng=np.random.default_rng(seed);self.pool={};self.corrupt_counts=dict(dropped=0,swapped=0)
  for scene in {r['scene'] for r in rows}:
   lo=starts[scene];hi=min([z for z in starts.values() if z>lo],default=len(owners));self.pool[scene]=np.flatnonzero((owners[lo:hi]>=0)&(frames[lo:hi]>0))+lo
 def augment(self,r,mi,meta,slot,corrupt):
  mask=mi>=0;out=mi.copy();mt=meta.copy();sl=slot.copy()
  if corrupt and mask.any() and r['target_GT']>=0:
   drop=(self.rng.random(mi.shape)<.2)&mask;out[drop]=-1;sl[drop]=-1;self.corrupt_counts['dropped']+=int(drop.sum());pool=self.pool[r['scene']];donors=pool[(self.owners[pool]!=r['target_GT'])&(self.frames[pool]<r['frame'])];swap=(self.rng.random(mi.shape)<.25)&(out>=0)
   if len(donors) and swap.any():
    d=self.rng.choice(donors,int(swap.sum()));out[swap]=d;sl[swap]=0;mt[swap,0]=.8;mt[swap,1]=np.minimum((r['frame']-self.frames[d])/r.get('fps',30.),10);self.corrupt_counts['swapped']+=len(d)
  return out,mt,sl
 def natural(self,rows,corrupt=False):
  B=len(rows);K=max(1,max(len(r['pair']) for r in rows));S=8;p=np.zeros((B,K,26),np.float32);q=np.zeros((B,12),np.float32);allowed=np.zeros((B,K),bool);pad=np.zeros((B,K),bool);labels=np.full((B,K),-1,np.int64);mi=np.full((B,K,S),-1,np.int32);meta=np.zeros((B,K,S,2),np.float32);slot=np.full((B,K,S),-1,np.int64);cur=[]
  for i,r in enumerate(rows):
   k=len(r['pair']);p[i,:k]=r['pair'];q[i]=r['query'];allowed[i,:k]=r['allowed'];pad[i,:k]=True;labels[i,:k]=r['labels'];mm,mt,ss=self.augment(r,r['memory'],r['meta'],r['slot_labels'],corrupt);mi[i,:k]=mm;meta[i,:k]=mt;slot[i,:k]=ss;cur.append(r['current'])
  return dict(pair=torch.from_numpy(p),query=torch.from_numpy(q),allowed=torch.from_numpy(allowed),pad=torch.from_numpy(pad),labels=torch.from_numpy(labels),memory=torch.from_numpy(self.vectors[np.maximum(mi,0)]),meta=torch.from_numpy(meta),current=torch.from_numpy(self.vectors[np.array(cur)]),mask=torch.from_numpy(mi>=0),slot_labels=torch.from_numpy(slot))
 def views(self,rows,corrupt=False):
  mi=[];meta=[];slot=[];cur=[];labels=[]
  for r in rows:
   mm,mt,ss=self.augment(r,r['memory'],r['meta'],r['slot_labels'],corrupt);mi.append(mm);meta.append(mt);slot.append(ss);cur.append(r['current']);valid=mm>=0;labels.append(1 if (ss[valid]==1).any() else 0 if np.all(ss[valid]==0) else -1)
  mi=np.array(mi);return dict(memory=torch.from_numpy(self.vectors[np.maximum(mi,0)]),meta=torch.tensor(np.array(meta)),current=torch.from_numpy(self.vectors[np.array(cur)]),mask=torch.from_numpy(mi>=0),slot_labels=torch.tensor(np.array(slot),dtype=torch.long),labels=torch.tensor(labels,dtype=torch.long))
