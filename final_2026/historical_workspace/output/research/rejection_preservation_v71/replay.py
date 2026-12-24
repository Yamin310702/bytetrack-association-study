import common as c
import torch,numpy as np,json,csv
from fusion import load,scorer
def main():
 p=c.verify();torch.set_num_threads(1);T=c.module('v71_runtime_tracker',c.ROOT/'selective_gap_gate_v48/tracker.py').Tracker;checks=[];methods=[]
 for seed in p['seeds']:
  models={}
  for name,key in [('V66_frozen','start_models'),('V69_frozen','V69_models')]:m,_=load(next(r['path'] for r in p[key] if r['seed']==seed));models[name]=m
  for arm in p['arms']:m,_=load(c.OUT/'models'/arm/f's{seed}'/'best.pt');models[arm]=m
  for e in [r for r in p['inputs'] if r['seed']==seed]:
   assert c.sha(e['cache'])==e['cache_sha256'];seq=e['sequence']
   with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
   for arm,m in models.items():
    before={k:v.clone() for k,v in m.state_dict().items()};t=T(e['info']['fps'],'Learned',scorer(m),max_low_gap=4,gate_mode='baseline');rows=[]
    for f in range(1,e['info']['validation_frames']+1):
     lo,hi=z['offsets'][f-1:f+1];rows.extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in t.update(z['boxes'][lo:hi],z['reid'][lo:hi])])
    assert all(torch.equal(v,before[k]) for k,v in m.state_dict().items());name=f'{arm}_s{seed}';exact=None
    if arm in ['V66_frozen','V69_frozen']:
     previous='V66_frozen' if arm=='V66_frozen' else 'rival_ambiguous';ref=np.loadtxt(c.V69/'results/tracking/validation_development_half/MOT17/trackers'/f'{previous}_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);out=np.asarray(rows);exact=out.shape==ref.shape and out.tobytes()==ref.tobytes();assert exact
    path=c.OUT/'tracking/validation_development_half/MOT17/trackers'/name/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as h:csv.writer(h).writerows(rows)
    c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),cache_sha256=e['cache_sha256'],GT_runtime=False));methods.append(name);checks.append(dict(seed=seed,scene=seq,arm=arm,weights_frozen=True,archive_exact=exact,frames=e['info']['validation_frames']));print('REPLAY',name,seq,flush=True)
 c.save(c.OUT/'methods.json',list(dict.fromkeys(methods)));c.save(c.OUT/'replay_checks.json',checks);c.verify()
if __name__=='__main__':main()
