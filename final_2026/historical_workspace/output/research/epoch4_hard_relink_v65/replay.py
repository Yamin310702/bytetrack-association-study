import common as c
import torch,numpy as np,csv,json
from network import load,scorer
from relink_tracker import Tracker
def main():
 p=c.prepare();c.lock_code('replay',['replay.py']);torch.set_num_threads(1);original=c.module('v65_original',c.ROOT/'selective_gap_gate_v48/tracker.py').Tracker;checks=[];events=[]
 for e in p['inputs']:
  seed=e['seed'];scene=e['sequence'];rank=next(x for x in p['rank_models'] if x['seed']==seed);normal,_=load(rank['path']);models={a:load(c.OUT/'models'/a/f's{seed}'/'best.pt')[0] for a in ['replay_head','e4_strict','e4_hard']};models['previous_v64']=load(c.V64/'results/models/learned_relink'/f's{seed}'/'best.pt')[0];before={a:{k:v.clone() for k,v in m.state_dict().items()} for a,m in dict(normal=normal,**models).items()};fn=scorer(normal)
  with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
  ts={a:Tracker(e['info']['fps'],'Learned',fn,max_low_gap=4,relink_enabled=a!='control',relink_scorer=scorer(models[a]) if a in models else fn) for a in p['arms']};plain=original(e['info']['fps'],'Learned',fn,max_low_gap=4);exports={a:[] for a in p['arms']}
  for f in range(1,e['info']['validation_frames']+1):
   lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi];ref=np.asarray(plain.update(d,v),float)
   for arm,t in ts.items():
    start=len(t.events);out=np.asarray(t.update(d,v),float)
    if arm=='control':assert out.shape==ref.shape and out.tobytes()==ref.tobytes()
    exports[arm].extend([[ff,tid,x,y,x2-x,y2-y,score,-1,-1,-1] for ff,tid,x,y,x2,y2,score in out]);events.extend(dict(seed=seed,sequence=scene,variant=f'{arm}_s{seed}',**r) for r in t.events[start:] if r['stage']=='relink')
  archive=np.loadtxt(e['reference_prediction'],delimiter=',',ndmin=2);assert np.asarray(exports['control']).shape==archive.shape and np.asarray(exports['control']).tobytes()==archive.tobytes()
  for arm,oldarm in [('candidate_frozen','candidate_frozen'),('previous_v64','learned_relink')]:
   path=c.V64/'results/tracking/validation_development_half/MOT17/trackers'/f'{oldarm}_s{seed}'/'data'/f'{scene}.txt';old=np.loadtxt(path,delimiter=',',ndmin=2);assert np.asarray(exports[arm]).shape==old.shape and np.asarray(exports[arm]).tobytes()==old.tobytes()
  assert all(torch.equal(v,before[a][k]) for a,m in dict(normal=normal,**models).items() for k,v in m.state_dict().items())
  for arm,t in ts.items():
   path=c.OUT/'tracking/validation_development_half/MOT17/trackers'/f'{arm}_s{seed}'/'data'/f'{scene}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(exports[arm])
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),cache_sha256=e['cache_sha256'],GT_runtime=False,normal_ranker_unchanged=True,relink_events=sum(x['stage']=='relink' for x in t.events)));print('REPLAY',seed,scene,arm,flush=True)
  checks.append(dict(seed=seed,sequence=scene,original_and_archived_E4_exact=True,V64_candidate_and_previous_model_exact=True,weights_unchanged=True,GT_runtime=False))
 c.save(c.OUT/'replay_checks.json',checks);c.save(c.OUT/'relink_events.json',events)
if __name__=='__main__':main()
