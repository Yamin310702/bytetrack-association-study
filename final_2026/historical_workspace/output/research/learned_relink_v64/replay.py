import common as c
import numpy as np,torch,csv
from network import load,scorer
from relink_tracker import Tracker
def main():
 p=c.prepare();torch.set_num_threads(1);original=c.module('v64_original',c.ROOT/'selective_gap_gate_v48/tracker.py').Tracker;checks=[];logs=[]
 for e in p['inputs']:
  seed=e['seed'];scene=e['sequence'];mi=next(x for x in p['rank_models'] if x['seed']==seed);m,_=load(mi['path']);fn=scorer(m);models={a:load(c.OUT/'models'/a/f's{seed}'/'best.pt')[0] for a in ['replay_head','learned_relink']};before={a:{k:v.clone() for k,v in mm.state_dict().items()} for a,mm in dict(normal=m,**models).items()}
  with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
  ts={a:Tracker(e['info']['fps'],'Learned',fn,max_low_gap=4,relink_enabled=a!='control',relink_scorer=scorer(models[a]) if a in models else fn) for a in p['arms']};plain=original(e['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');exports={a:[] for a in p['arms']}
  for f in range(1,e['info']['validation_frames']+1):
   lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi];ref=np.asarray(plain.update(d,v),float)
   for arm,t in ts.items():
    start=len(t.events);out=np.asarray(t.update(d,v),float)
    if arm=='control':assert out.shape==ref.shape and out.tobytes()==ref.tobytes()
    exports[arm].extend([[ff,tid,x,y,x2-x,y2-y,score,-1,-1,-1] for ff,tid,x,y,x2,y2,score in out]);logs.extend(dict(seed=seed,sequence=scene,variant=f'{arm}_s{seed}',**r) for r in t.events[start:] if r['stage']=='relink')
  archive=np.loadtxt(e['reference_prediction'],delimiter=',',ndmin=2);assert np.asarray(exports['control']).shape==archive.shape and np.asarray(exports['control']).tobytes()==archive.tobytes()
  assert all(torch.equal(v,before[a][k]) for a,mm in dict(normal=m,**models).items() for k,v in mm.state_dict().items())
  for arm,t in ts.items():
   target=c.OUT/'tracking/validation_development_half/MOT17/trackers'/f'{arm}_s{seed}'/'data'/f'{scene}.txt';target.parent.mkdir(parents=True,exist_ok=True)
   with target.open('w',newline='') as h:csv.writer(h).writerows(exports[arm])
   c.save(target.with_suffix('.json'),dict(prediction_sha256=c.sha(target),cache_sha256=e['cache_sha256'],normal_ranker_sha256=mi['sha256'],GT_runtime=False,relink_events=sum(x['stage']=='relink' for x in t.events),eligible_edges=sum(x['eligible_edges'] for x in t.relink_stats)))
   print('REPLAY',seed,scene,arm,'relinks',sum(x['stage']=='relink' for x in t.events),flush=True)
  checks.append(dict(seed=seed,sequence=scene,frames=e['info']['validation_frames'],original_offmode_byte_exact=True,archive_byte_exact=True,all_weights_unchanged=True,GT_runtime=False))
 c.save(c.OUT/'replay_checks.json',checks);c.save(c.OUT/'relink_events.json',logs);print('ALL REPLAYS COMPLETE',flush=True)
if __name__=='__main__':main()
