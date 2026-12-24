"""Collect new causal history/context features; no GT values are read here."""
import common129 as c
from features129 import Context
import numpy as np,gzip,pickle,json
def main():
 p=c.verify();assert not (c.OUT/'collection_started.json').exists();c.save(c.OUT/'collection_started.json',dict(GT_read=False));files=[];checks=[]
 for inp in p['inputs']:
  seq=inp['scene'];ctx=Context(inp['fps']);aux=[];queries=0
  with np.load(inp['cache']) as z:dd=z['boxes'].copy();vv=z['reid'].copy();off=z['offsets'].copy()
  path=c.OUT/'features'/f'{seq}.pkl.gz';path.parent.mkdir(parents=True,exist_ok=True)
  with gzip.open(path,'wb',compresslevel=2) as h:
   for (fr,_),r in zip(c.parent.data.frames(seq),c.parent.records(seq),strict=True):
    f=fr['frame'];assert f==r['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];out=dict(r)
    for view in ['stock','extended']:
     out[view]=ctx.queries(r[view],d,v,f)
     for a,b in zip(r[view],out[view]):
      for k in ['pair','query','allowed']:assert np.array_equal(a[k],b[k])
    if f%5==0:
     for s in fr['pre']:
      if s['confirmed'] and f-s['last_seen']-1<=2*inp['fps'] and len(ctx.hist[s['id']])>=2:
       x,refs=ctx.source(s['id'],f);aux.append(dict(scene=seq,frame=f,source_ID=s['id'],source=x,refs=refs))
    pickle.dump(out,h,protocol=5);queries+=len(r['extended']);ctx.step(fr['events'],d,v)
   assert f==inp['frames']
  ap=c.OUT/'aux_raw'/f'{seq}.pkl';ap.parent.mkdir(parents=True,exist_ok=True)
  with ap.open('wb') as h:pickle.dump(aux,h,protocol=5)
  files.extend(dict(path=str(x),sha256=c.sha(x)) for x in [path,ap]);checks.append(dict(scene=seq,frames=f,unique_natural_queries=queries,source_snapshots=len(aux),causal=True,original_features_exact=True));print('COLLECT',checks[-1],flush=True)
 c.save(c.OUT/'feature_lock.json',dict(files=files,checks=checks,GT_read=False))
if __name__=='__main__':main()
