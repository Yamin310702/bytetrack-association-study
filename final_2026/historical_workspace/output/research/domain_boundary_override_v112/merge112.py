import common112 as c
import json,csv,shutil,gzip,pickle,numpy as np
p=c.verify();assert not (c.OUT/'mining_complete.json').exists();manifest=[];layout={};checks=[]
for seq in c.NEW:
 worker=c.OUT/'workers'/seq;wp=json.loads((worker/'plan.json').read_text());assert wp['parent_extraction_plan_sha256']==c.sha(c.OUT/'plan.json');done=json.loads((worker/'mining_complete.json').read_text());assert done['all_weights_and_buffers_unchanged'];assert done['no_GT_runtime']
 for name in ['cache','traces']:
  src=worker/name/(seq+('.npz' if name=='cache' else '.pkl.gz'));target=c.OUT/name/src.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,target);assert c.sha(src)==c.sha(target)
 for r in done['predictions']:
  src=c.Path(r['path']);assert c.sha(src)==r['sha256'];target=c.OUT/src.relative_to(worker);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,target);shutil.copy2(src.with_suffix('.json'),target.with_suffix('.json'));manifest.append(dict(path=str(target),sha256=c.sha(target)))
 for r in done['checks']:
  r=dict(r);r.update(cache=str(c.OUT/'cache'/f'{seq}.npz'),trace=str(c.OUT/'traces'/f'{seq}.pkl.gz'));checks.append(r)
 layout.update(json.loads((worker/'mining_layout.json').read_text()))
def equal(a,b):
 if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
 if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
 if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
 return a==b
prefix=c.OUT/'sequential_attempt_1/traces/dancetrack0001.pkl.gz';n=0
with gzip.open(prefix,'rb') as old,gzip.open(c.OUT/'traces/dancetrack0001.pkl.gz','rb') as new:
 while True:
  try:r=pickle.load(old)
  except (EOFError,OSError):break
  rr=pickle.load(new);assert equal(r,rr),('sequential_parallel_prefix_diff',n+1);n+=1
assert n>0;c.save(c.OUT/'parallel_numerical_controls.json',dict(completed_original_prefix_records_exact=n,source=str(prefix),comparison='Every array/dict/list/scalar in each surviving complete sequential frame record equals parallel frame record.',same_frozen_models_and_precision=True));c.save(c.OUT/'mining_layout.json',layout);c.save(c.OUT/'mining_complete.json',dict(methods=['V82','V95','V108'],predictions=manifest,checks=checks,all_weights_and_buffers_unchanged=True,no_GT_runtime=True,parallel_extraction=True,sequential_prefix_records_exact=n));c.verify();print('All parallel scenes locked; sequential prefix exact:',n,flush=True)
