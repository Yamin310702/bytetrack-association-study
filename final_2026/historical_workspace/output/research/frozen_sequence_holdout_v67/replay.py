import common as c
import torch,numpy as np,json,csv
from network import load as load_base,scorer as base_scorer
from fusion import load as load_fusion,scorer
def main():
 p=c.verify();torch.set_num_threads(1);Tracker=c.module('v67_frozen_original_tracker',c.ROOT/'selective_gap_gate_v48/tracker.py').Tracker;seqs=json.loads((c.OUT/'readiness.json').read_text())['sequences'];checks=[]
 for seed in p['seeds']:
  models={}
  for method in p['methods']:
   mi=next(r for r in p['models'] if r['seed']==seed and r['method']==method);m,_=(load_base if method=='E4_baseline' else load_fusion)(mi['path']);models[method]=(m,mi,base_scorer(m) if method=='E4_baseline' else scorer(m))
  before={name:{k:v.clone() for k,v in m.state_dict().items()} for name,(m,_,_) in models.items()}
  for s in seqs:
   seq=s['sequence'];cp=c.OUT/'cache'/f's{seed}'/f'{seq}.npz';meta=json.loads(cp.with_suffix('.json').read_text());assert c.sha(cp)==meta['sha256']
   with np.load(cp) as zz:z={k:zz[k] for k in zz.files}
   for method,(m,mi,predict) in models.items():
    t=Tracker(s['fps'],'Learned',predict,max_low_gap=4,gate_mode='baseline');rows=[]
    for f in range(1,s['frames']+1):
     a,b=z['offsets'][f-1:f+1]
     for ff,tid,x,y,x2,y2,sc in t.update(z['boxes'][a:b],z['reid'][a:b]):rows.append([ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1])
    assert all(torch.equal(v,before[method][k]) for k,v in m.state_dict().items());path=c.OUT/'tracking/external/MOT17/trackers'/f'{method}_s{seed}'/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as h:csv.writer(h).writerows(rows)
    c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),model_sha256=mi['sha256'],cache_sha256=meta['sha256'],GT_runtime=False));checks.append(dict(method=method,seed=seed,sequence=seq,frames=s['frames'],weights_unchanged=True,GT_runtime=False));print('REPLAY',method,seed,seq,flush=True)
 c.save(c.OUT/'replay_checks.json',checks);c.save(c.OUT/'methods.json',[f'{m}_s{s}' for s in p['seeds'] for m in p['methods']])
if __name__=='__main__':main()
