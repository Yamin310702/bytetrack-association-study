"""Restore one changed row to V66 scores, then continue frozen V69.
Exhaustive post-hoc analysis of all 103 changed queries on V69 trajectories.
No training or deployable rule selection; never replace the original V69 table.
"""
from boot import c,OUT,OLD,NEW
import torch,numpy as np,json,csv,argparse
from fusion import load
def plan():
 qs=[json.loads(x) for x in (OUT/'changed_queries.jsonl').open() if json.loads(x)['method']==NEW];cases=[]
 for i,q in enumerate(qs):cases.append(dict(case=f"q{i:03d}_s{q['seed']}_f{q['frame']}_T{q['track_id']}",seed=q['seed'],sequence=q['sequence'],frame=q['frame'],original_frame=q['original_frame'],stage=q['stage'],track_id=q['track_id'],old_det=q['old_det'],new_det=q['new_det']))
 p=c.verify()
 for seed in p['seeds']:
  for seq in p['comparison_scenes']:cases.append(dict(case=f'control_s{seed}_{seq}',seed=seed,sequence=seq,frame=None,original_frame=None,stage=None,track_id=None))
 result=dict(task='Exhaustive same-state row interventions on every changed V69 query',posthoc_only=True,no_training_or_policy_selection=True,cases=cases)
 c.save(OUT/'diagnostic_plan.json',result);print('PLANNED',len(cases),flush=True)
def main(seed):
 p=c.verify();torch.set_num_threads(1);T=c.module('v70_diagnostic_tracker',c.ROOT/'selective_gap_gate_v48/tracker.py').Tracker;old,_=load(next(r['path'] for r in p['start_models'] if r['seed']==seed));new,_=load(c.OUT/'models'/NEW/f's{seed}'/'best.pt');cases=json.loads((OUT/'diagnostic_plan.json').read_text())['cases'];checks=[]
 for entry in [r for r in p['inputs'] if r['seed']==seed]:
  seq=entry['sequence'];info=entry['info']
  with np.load(entry['cache']) as zz:z={k:zz[k] for k in zz.files}
  archive=np.loadtxt(c.OUT/'tracking/validation_development_half/MOT17/trackers'/f'{NEW}_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2)
  for case in [r for r in cases if r['seed']==seed and r['sequence']==seq]:
   context={};applied=[]
   def observer(f,stage,pool,indices,*unused):context.update(frame=f,stage=stage,tracks=[t.id for t in pool])
   def predict(pf,qf):
    with torch.no_grad():
     a,b=new(torch.from_numpy(pf),torch.from_numpy(qf));a=a.numpy().copy();b=b.numpy().copy()
     if case['frame']==context['frame'] and case['stage']==context['stage'] and case['track_id'] in context['tracks']:
      i=context['tracks'].index(case['track_id']);oa,ob=old(torch.from_numpy(pf),torch.from_numpy(qf));a[i]=oa.numpy()[i];b[i]=ob.numpy()[i];applied.append((context['frame'],context['stage'],case['track_id']))
    return a,b
   t=T(info['fps'],'Learned',predict,observer=observer,max_low_gap=4,gate_mode='baseline');rows=[]
   for f in range(1,info['validation_frames']+1):
    lo,hi=z['offsets'][f-1:f+1];rows.extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in t.update(z['boxes'][lo:hi],z['reid'][lo:hi])])
   out=np.asarray(rows);cut=case['frame'];aa=archive if cut is None else archive[archive[:,0]<cut];bb=out if cut is None else out[out[:,0]<cut];assert aa.shape==bb.shape and aa.tobytes()==bb.tobytes();assert len(applied)==(0 if cut is None else 1)
   target=OUT/'diagnostic_tracking'/case['case']/'data'/f'{seq}.txt';target.parent.mkdir(parents=True,exist_ok=True)
   with target.open('w',newline='') as h:csv.writer(h).writerows(rows)
   c.save(target.with_suffix('.json'),dict(prediction_sha256=c.sha(target),case=case,GT_runtime=False,posthoc_only=True));checks.append(dict(case=case['case'],prefix_archive_exact=True,applied=len(applied),control_archive_exact=cut is None));print('DIAGNOSTIC',case['case'],flush=True)
 c.save(OUT/f'diagnostic_checks_s{seed}.json',checks);c.verify()
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int);a.add_argument('--plan',action='store_true');x=a.parse_args();plan() if x.plan else main(x.seed)
