import common as c
import torch,numpy as np

def read(path):
 loaded=np.load(path);z={k:loaded[k] for k in loaded.files};loaded.close();rows=[]
 for i in range(len(z['query'])):
  a,b=z['offsets'][i:i+2];rows.append(tuple(torch.from_numpy(v.copy()) for v in [z['pair'][a:b],z['query'][i],z['prior'][a:b],z['labels'][a:b].astype(np.int64)]))
 return rows
def load():
 p=c.verify();old=[];val=[]
 for e in p['group_files']:(old if e['phase']=='train' else val).extend(read(e['path']))
 new=read(p['new_data']);assert (len(old),len(new),len(val))==(20192,32,2577);return old,new,val
def pack(rows):
 n=len(rows);mx=max(len(r[3]) for r in rows);p=torch.zeros(n,mx,18);q=torch.stack([r[1] for r in rows]);prior=torch.zeros(n,mx);labels=torch.full((n,mx),-1,dtype=torch.long)
 for i,(a,b,s,y) in enumerate(rows):p[i,:len(y)]=a;prior[i,:len(y)]=s;labels[i,:len(y)]=y
 return p,q,prior,labels
def batch(data,ids):return tuple(x[ids] for x in data)
def orders(seed,epoch):
 g=torch.Generator().manual_seed(seed+epoch*10000);base=torch.randperm(20192,generator=g);extra=torch.randperm(20192,generator=g)[:32];hard=20192+torch.randperm(32,generator=g);perm=torch.randperm(20224,generator=g);control=torch.cat([base,extra])[perm];experiment=torch.cat([base,hard])[perm]
 g2=torch.Generator().manual_seed(seed+epoch*10000+6754);oldpos=torch.nonzero(experiment<20192).flatten();pos=oldpos[torch.randperm(len(oldpos),generator=g2)[:170]];draws=torch.cat([torch.randperm(32,generator=g2) for _ in range(6)])[:170];experiment[pos]=20192+draws
 mask=experiment>=20192;counts=torch.bincount(experiment[mask]-20192,minlength=32);assert torch.equal(control[~mask],experiment[~mask]) and int(mask.sum())==202 and int(counts.min())==6 and int(counts.max())==7
 return control,experiment
