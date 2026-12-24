"""Post-training descriptive audit only. No checkpoint or settings change."""
import common127 as c
import torch,pickle,numpy as np,json
from model95 import load
def main():
 p=c.verify();rows=pickle.load(open(c.OUT/'examples.pkl','rb'));out=[]
 for seed in p['seeds']:
  for held in p['scenes']:
   ref=next(r for r in p['models'] if r['seed']==seed and r['scene']==held);m,_=load(ref['path']);rr=[r for r in rows if r['scene']!=held and r['view']=='extended'];longp=np.concatenate([r['pair'][r['long_mask']&(r['labels']==1)] for r in rr]);longn=np.concatenate([r['pair'][r['long_mask']&(r['labels']==0)] for r in rr]);lp=((longp-m.pm.numpy())/m.ps.numpy());ln=((longn-m.pm.numpy())/m.ps.numpy())
   out.append(dict(seed=seed,held=held,fit_long_positive_pairs=len(longp),fit_long_negative_pairs=len(longn),positive_pairs_any_clipped=int((np.abs(lp)>8).any(1).sum()),negative_pairs_any_clipped=int((np.abs(ln)>8).any(1).sum()),normalization_never_refit=True))
 for r in p['models']+p['GT']:assert c.sha(r['path'])==r['sha256']
 for r in p['inputs']:assert c.sha(r['cache'])==r['cache_sha256']
 c.save(c.OUT/'clipping_audit.json',dict(rows=out,all_frozen_models_GT_and_caches_hashes_unchanged=True))
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
