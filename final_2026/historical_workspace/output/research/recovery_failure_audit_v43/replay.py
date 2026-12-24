"""GT-free archive, or non-mutating source-stage observer replay."""
import common as c
import json,argparse,copy,gzip

def main(scene,mode):
 plan=c.verify();c.setup();import torch,numpy as np
 from gap_tracker import Tracker
 from network import load,scorer
 from matching_geometry import hold_observed_size
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 inp=next(e for e in plan['inputs'] if e['sequence']==scene);assert c.sha(inp['cache'])==inp['cache_sha256'];z0=np.load(inp['cache']);z={k:z0[k] for k in z0.files};z0.close()
 queries=json.loads((c.OUT/'aligned'/f'{scene}.json').read_text()) if mode=='observe' else []
 for method in plan['methods']:
  name=method['name'];score=scorer(load(method['path'])[0]) if method['arm']=='Learned' else None;t=Tracker(inp['info']['fps'],method['arm'],score,max_low_gap=4);observations=[];byframe={};snapshots=[]
  for q in queries:
   if q['method']==name and q['category']=='needs_stage_diagnosis':byframe.setdefault(q['return_frame'],[]).append(q)
  active=None
  def observe(frame,stage,pool,indices,pf,qf,mask,prior,allowed,gallery):
   if active is None:return
   wanted={q['anchor_track'] for q in active['queries']};ids=[i for i,a in enumerate(pool) if a.id in wanted]
   if not ids:return
   if score is not None:
    dp,dq=score(pf,qf);reward=prior.copy();reward[mask]+=(dp-dq[:,None])[mask]
   else:dp=np.zeros_like(prior);dq=np.zeros(len(pool));reward=None
   for i in ids:active['stages'].append(dict(stage=stage,source_track=pool[i].id,indices=list(map(int,indices)),allowed=allowed[i].tolist(),model_mask=mask[i].tolist(),prior=prior[i].tolist(),pair_residual=dp[i].tolist(),no_match_residual=float(dq[i]),reward=reward[i].tolist() if reward is not None else None,pair_features=pf[i].tolist(),query_features=qf[i].tolist()))
  if mode=='observe':t.observer=observe
  for f in range(1,inp['info']['validation_frames']+1):
   active=None
   if f in byframe:
    wanted={q['anchor_track'] for q in byframe[f]};pre=[]
    for a in t.tracks:
     if a.id not in wanted:continue
     before=a.filter.x.tobytes()+a.filter.P.tobytes();b=copy.deepcopy(a.filter).predict()
     if a.confirmed and a.state=='lost':b=hold_observed_size(b,a.box)
     assert before==a.filter.x.tobytes()+a.filter.P.tobytes();pre.append(dict(id=a.id,last_seen=a.last_seen,confirmed=a.confirmed,state=a.state,predicted_box=b.tolist(),history=[dict(frame=h[0],box=h[1].tolist(),score=h[2]) for h in a.history]))
    active=dict(frame=f,queries=byframe[f],pre_sources=pre,stages=[])
   lo,hi=z['offsets'][f-1:f+1];before=len(t.events);out=t.update(z['boxes'][lo:hi],z['reid'][lo:hi]);events=t.events[before:];index={e['track_id']:e['det_index'] for e in events}
   for row in out:observations.append([f,int(row[1]),int(index[row[1]])])
   if active is not None:active['events']=events;active['outputs']=[int(o[1]) for o in out];snapshots.append(active)
   if f%250==0:print(mode,scene,name,f,flush=True)
  a=np.array(observations,np.int64).reshape(-1,3);path=c.OUT/'archive'/scene/f'{name}.npz'
  if mode=='archive':
   path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,observations=a);c.save(path.with_suffix('.json'),dict(sha256=c.sha(path),scene=scene,method=name,frames=inp['info']['validation_frames'],cache_sha256=inp['cache_sha256'],GT_used=False))
  else:
   b=np.load(path)['observations'];assert a.shape==b.shape and a.tobytes()==b.tobytes(),'Observer changed outputs';p=c.OUT/'snapshots'/scene/f'{name}.json.gz';p.parent.mkdir(parents=True,exist_ok=True)
   with gzip.open(p,'wt') as h:json.dump(snapshots,h)
   c.save(p.with_suffix('.check.json'),dict(observer_numeric_outputs_byte_exact=True,frames=inp['info']['validation_frames'],snapshot_frames=len(snapshots),snapshot_sha256=c.sha(p),source_capture_not_mutating=True))
 c.verify();print(mode,scene,'COMPLETE',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--scene',required=True);p.add_argument('--mode',choices=['archive','observe'],required=True);a=p.parse_args();main(a.scene,a.mode)
