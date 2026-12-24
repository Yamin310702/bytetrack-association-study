import common as c
import json
import numpy as np
import torch

def groups(kind,phase):
 if kind=='old':inventory=json.loads(c.Path(c.verify()['old_inventory']).read_text());root=c.V31/'results'
 else:inventory=json.loads((c.OUT/f'{dict(natural="long",simulated="aug",jitter="jitter")[kind]}_inventory.json').read_text());root=c.OUT
 result=[]
 for r in inventory:
  if r['phase']!=phase:continue
  path=root/r['path'];assert c.sha(path)==r['sha256'];loaded=np.load(path);z={k:loaded[k] for k in loaded.files};loaded.close()
  for i in range(len(z['query'])):
   lo,hi=z['offsets'][i:i+2];p=torch.from_numpy(z['pair'][lo:hi].copy()).float();q=torch.from_numpy(z['query'][i].copy()).float();prior=torch.from_numpy(z['prior'][lo:hi].copy()).float();lab=torch.from_numpy(z['labels'][lo:hi].copy()).long();assert p.shape==(len(lab),18) and q.shape==(9,) and len(prior)==len(lab) and (lab>=0).any();result.append((p,q,prior,lab))
 return result

def pack(rows):
 assert rows;maxc=max(len(r[3]) for r in rows);n=len(rows);p=torch.zeros(n,maxc,18);q=torch.stack([r[1] for r in rows]);prior=torch.zeros(n,maxc);labels=torch.full((n,maxc),-1,dtype=torch.long)
 for i,(a,b,s,y) in enumerate(rows):p[i,:len(y)]=a;prior[i,:len(y)]=s;labels[i,:len(y)]=y
 return p,q,prior,labels

def batch(data,indices):return tuple(a[indices] for a in data)
def orders(seed,epoch,nold,nlong):
 g=torch.Generator().manual_seed(seed+10000*epoch);old=torch.randperm(nold,generator=g)[:18424];g2=torch.Generator().manual_seed(seed+10000*epoch+4567);pos=torch.randperm(18424,generator=g2)[:4606];cycles=(4606+nlong-1)//nlong;new=torch.cat([torch.randperm(nlong,generator=g2) for _ in range(cycles)])[:4606];target=old.clone();target[pos]=nold+new;mask=torch.ones(18424,dtype=torch.bool);mask[pos]=False;assert torch.equal(old[mask],target[mask]) and int(mask.sum())==13818;return old,target,pos
