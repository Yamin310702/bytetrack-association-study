import common as c
import numpy as np,torch,json,csv
from network import load,scorer
from pending_tracker import Tracker
def main():
 p=c.prepare();torch.set_num_threads(1);original=c.module('v62_original',c.ROOT/'selective_gap_gate_v48/tracker.py').Tracker;checks=[];logs=[]
 for e in p['inputs']:
  seed=e['seed'];scene=e['sequence'];mi=next(r for r in p['rank_models'] if r['seed']==seed);m,_=load(mi['path']);before={k:v.clone() for k,v in m.state_dict().items()};fn=scorer(m)
  with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
  trackers={a:Tracker(e['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline',pending_mode='off' if a=='control' else a) for a in p['arms']};plain=original(e['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');exports={a:[] for a in p['arms']}
  for f in range(1,e['info']['validation_frames']+1):
   lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi];ref=np.asarray(plain.update(d,v),float)
   for arm,t in trackers.items():
    out=np.asarray(t.update(d,v),float)
    if arm=='control':assert out.shape==ref.shape and out.tobytes()==ref.tobytes(),'Off pending changed original tracker'
    exports[arm].extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in out])
  archived=np.loadtxt(e['reference_prediction'],delimiter=',',ndmin=2);assert np.array_equal(np.array(exports['control']),archived);assert all(torch.equal(v,before[k]) for k,v in m.state_dict().items())
  for arm,t in trackers.items():
   method=f'{arm}_s{seed}';target=c.OUT/'tracking/validation_development_half/MOT17/trackers'/method/'data'/f'{scene}.txt';target.parent.mkdir(parents=True,exist_ok=True)
   with target.open('w',newline='') as h:csv.writer(h).writerows(exports[arm])
   c.save(target.with_suffix('.json'),dict(prediction_sha256=c.sha(target),source_cache_sha256=c.sha(e['cache']),ranker_sha256=c.sha(mi['path']),GT_runtime=False));logs.extend(dict(seed=seed,sequence=scene,variant=method,**r) for r in t.pending.logs);print('REPLAY',seed,scene,arm,t.pending.stats,flush=True)
  checks.append(dict(seed=seed,sequence=scene,frames=e['info']['validation_frames'],original_offmode_byte_exact=True,archived_epoch4_numeric_exact=True,weights_unchanged=True,GT_runtime=False))
 c.save(c.OUT/'replay_checks.json',checks);c.save(c.OUT/'pending_events.json',logs);print('ALL REPLAYS COMPLETE',flush=True)
if __name__=='__main__':main()
