"""Full known-development output parity; no new holdout payload read."""
import common as c
import torch,numpy as np
from network import load as load_base,scorer as base_scorer
from fusion import load as load_fusion,scorer
def main():
 p=c.verify();torch.set_num_threads(1);Tracker=c.module('v67_original_preflight',c.ROOT/'selective_gap_gate_v48/tracker.py').Tracker;old=__import__('json').loads((c.V66/'results/plan.json').read_text());checks=[]
 for e in old['inputs']:
  with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
  for method,arm in [('E4_baseline','control'),('adaptive_original_IoU','adaptive_original_gate')]:
   mi=next(m for m in p['models'] if m['seed']==e['seed'] and m['method']==method);m,_=(load_base if method=='E4_baseline' else load_fusion)(mi['path']);predict=base_scorer(m) if method=='E4_baseline' else scorer(m);t=Tracker(e['info']['fps'],'Learned',predict,max_low_gap=4,gate_mode='baseline');rows=[]
   for f in range(1,e['info']['validation_frames']+1):
    a,b=z['offsets'][f-1:f+1]
    for ff,tid,x,y,x2,y2,s in t.update(z['boxes'][a:b],z['reid'][a:b]):rows.append([ff,tid,x,y,x2-x,y2-y,s,-1,-1,-1])
   path=c.V66/'results/tracking/validation_development_half/MOT17/trackers'/f'{arm}_s{e["seed"]}'/'data'/f'{e["sequence"]}.txt';ref=np.loadtxt(path,delimiter=',',ndmin=2);now=np.asarray(rows,float);assert now.shape==ref.shape and now.tobytes()==ref.tobytes();checks.append(dict(method=method,seed=e['seed'],sequence=e['sequence'],archive_byte_exact=True))
 c.save(c.OUT/'preflight.json',dict(checks=checks,new_payload_read=False));print('PREFLIGHT:12full archived outputs exact',flush=True)
if __name__=='__main__':main()
