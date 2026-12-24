"""Frozen-model, post-hoc causal interventions. No training or policy selection."""
from boot import *
import torch,numpy as np,csv,collections
from fusion import load as base_load,scorer
from model import load,choose
from tracker import Tracker
from proposals import propose,NAMES

def main():
 p=c.verify();torch.set_num_threads(1)
 actions=[r for r in json.loads((c.OUT/'recovery_actions.json').read_text()) if r['seed']==SEED and r['arm']=='anti_handoff']
 cases=[]
 for e in [r for r in p['inputs'] if r['seed']==SEED]:
  seq=e['sequence'];frames=[a['frame'] for a in actions if a['sequence']==seq]
  for name,skip in [('V71',frames),('V74',[])]+[(f'skip_f{f}',[f]) for f in frames]+([('skip_f3_f73',[3,73])] if seq=='MOT17-13-FRCNN' else []):
   cases.append(dict(case=seq[6:8]+'_'+name,sequence=seq,skip_frames=skip,arm=name))
 plan=dict(task='V74 seed2 extra-switch causality audit',seed=SEED,cases=cases,all_six_original_actions_tested=True,no_training=True,no_threshold_or_checkpoint_selection=True,no_V67_access=True,posthoc_only_not_deployable_policy=True,source_plan_sha256=c.sha(c.OUT/'plan.json'),model_sha256=c.sha(c.OUT/'models'/f's{SEED}'/'best.pt'))
 c.save(OUT/'plan.json',plan);c.save(OUT/'freeze_lock.json',dict(sha256=c.sha(OUT/'plan.json')))
 base,_=base_load(next(r['path'] for r in p['models'] if r['seed']==SEED));fn=scorer(base);recovery,_=load(c.OUT/'models'/f's{SEED}'/'best.pt');checks=[];allactions=[];allevents=[]
 owner=c.module('v75_owner',ROOT/'recovery_failure_audit_v43/labels.py').owner
 # GT is attached only to diagnostic logs; callback decisions use only original choose().
 for e in [r for r in p['inputs'] if r['seed']==SEED]:
  seq=e['sequence'];info=e['info'];offset=info['first_original_frame']-1
  with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
  assert c.sha(e['cache'])==e['cache_sha256']
  gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);gtframes={f:gt[gt[:,0]==f+offset] for f in range(1,info['validation_frames']+1)}
  def own(f,b):return owner(b,gtframes[f])
  for case in [r for r in cases if r['sequence']==seq]:
   name=case['case'];t=Tracker(info['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');rows=[];logs=[];snap={};native_lookup={}
   # Native matches describe the archived trajectory only, never intervention runtime.
   for h in read(c.OUT/'tracking/validation_development_half/CLEAR_matches.csv'):
    if h['sequence']==seq and h['variant']==f'anti_handoff_s{SEED}':native_lookup[(int(h['frame']),int(h['track_id']))]=h
   def policy(tt,pred,d,v,ut,ud,out):
    rr=propose(tt,pred,d,v,ut,ud,out,fn);pairs=choose(recovery,rr,anti=True)
    for tid,k in pairs:
     r=next(r for r in rr if r['track_id']==tid and r['det_index']==k);tr=next(o for o in tt.tracks if o.id==tid)
     with torch.no_grad():logits=recovery(torch.from_numpy(r['features'])[None])[0];sig=logits.sigmoid().tolist()
     logs.append(dict(case=name,sequence=seq,frame=tt.frame,original_frame=tt.frame+offset,track_id=tid,det_index=k,applied=tt.frame not in case['skip_frames'],confirmed=r['confirmed'],gap=r['gap'],safe_score=sig[0],risk_score=sig[1],features=dict(zip(NAMES,map(float,r['features']))),source_history=[dict(frame=f,original_frame=f+offset,GT=own(f,b),box=b.tolist(),score=sc) for f,b,sc in tr.history],target_GT=own(tt.frame,d[k,:4]),target_box=d[k,:4].tolist(),det_score=float(d[k,4]),gallery_frame=tt.gallery[tid][2],matched_tracks=[dict(track_id=o.id,GT=own(tt.frame,o.box),box=o.box.tolist()) for o in tt.tracks if o.id in ut]))
    return [] if tt.frame in case['skip_frames'] else pairs
   t.late_policy=None if case['arm']=='V71' else policy
   for f in range(1,info['validation_frames']+1):
    lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi]
    before={o.id:dict(source_last_frame=o.last_seen,source_confirmed=o.confirmed,source_history=[dict(frame=ff,GT=own(ff,b)) for ff,b,sc in o.history[-5:]]) for o in t.tracks};start=len(t.events)
    out=t.update(d,v);rows.extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in out])
    if case['arm'] in ['V71','V74']:
     for ev in t.events[start:]:allevents.append(dict(case=name,sequence=seq,original_frame=f+offset,**ev,target_GT=own(f,d[ev['det_index'],:4]),**before.get(ev['track_id'],{})))
   a=np.asarray(rows);original=np.loadtxt(archive('anti_handoff',seq),delimiter=',',ndmin=2);cut=min(case['skip_frames']) if case['skip_frames'] else None
   if case['arm'] in ['V71','V74']:
    b=np.loadtxt(archive('V71' if case['arm']=='V71' else 'anti_handoff',seq),delimiter=',',ndmin=2);assert a.shape==b.shape and a.tobytes()==b.tobytes()
   if cut is not None:
    aa=a[a[:,0]<cut];bb=original[original[:,0]<cut];assert aa.shape==bb.shape and aa.tobytes()==bb.tobytes()
   path=OUT/'tracking'/name/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rows)
   c.save(path.with_suffix('.json'),dict(sha256=c.sha(path),posthoc_only=True,GT_free_decisions=True))
   checks.append(dict(case=name,archive_exact=case['arm'] in ['V71','V74'],prefix_before_intervention_exact=True,rows=len(rows),selected_actions=len(logs),applied_actions=sum(r['applied'] for r in logs),skipped_selected_actions=sum(not r['applied'] for r in logs)));allactions.extend(logs);print('DONE',name,checks[-1],flush=True)
 c.save(OUT/'replay_checks.json',checks);c.save(OUT/'actions.json',allactions);c.save(OUT/'events.json',allevents);c.verify()
if __name__=='__main__':main()
