import common as c
import torch,numpy as np,json,csv,collections
from tracker import Tracker
from network import load as load_base,scorer as base_scorer
from fusion import Fusion,load as load_fusion,scorer
def bucket(gap):return '0' if gap==0 else '1–4' if gap<=4 else '5–15' if gap<=15 else '16+'
def main():
 p=c.prepare();c.lock_code('replay',['replay.py']);torch.set_num_threads(1);original=c.module('v66_reference_tracker',c.ROOT/'selective_gap_gate_v48/tracker.py').Tracker;owner=c.module('v66_recovery_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;checks=[];recoveries=[];alpha_rows=[]
 for e in p['inputs']:
  seed=e['seed'];scene=e['sequence'];fps=e['info']['fps'];base,_=load_base(next(r['path'] for r in p['rank_models'] if r['seed']==seed));models={a:load_fusion(c.OUT/'models'/a/f's{seed}'/'best.pt')[0] for a in ['fixed','adaptive']};before={a:{k:v.clone() for k,v in m.state_dict().items()} for a,m in dict(base=base,**models).items()};fn=base_scorer(base)
  with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
  gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==e['info']['first_original_frame']+f-1] for f in range(1,e['info']['validation_frames']+1)};owner_cache={}
  def own(f,b):
   key=(int(f),np.asarray(b,np.float64).tobytes())
   if key not in owner_cache:owner_cache[key]=owner(b,gg[int(f)])
   return owner_cache[key]
  ts={};plains={};snaps={a:{} for a in p['arms']};stats=collections.defaultdict(lambda:dict(edges=0,alpha_sum=0.,delta_sum=0.))
  def observer(arm,model):
   def observe(frame,stage,pool,indices,pf,qf,mask,prior,allowed,gallery):
    details=None
    if model is not None:
     with torch.no_grad():_,_,details=model(torch.from_numpy(pf),torch.from_numpy(qf),True)
    for i,t in enumerate(pool):
     gap=frame-t.last_seen-1
     if details is not None:
      mm=mask[i];aa=details['alpha'][i].numpy()[mm];dd=details['delta'][i].numpy()[mm];st=stats[(arm,stage,bucket(gap))];st['edges']+=len(aa);st['alpha_sum']+=float(aa.sum());st['delta_sum']+=float(dd.sum())
     if gap<1:continue
     when=gallery[t.id][2] if t.id in gallery else None;gh=next((h for h in t.history if h[0]==when),None) if when is not None else None
     for j in np.flatnonzero(allowed[i]):
      learned=bool(mask[i,j]);snaps[arm][(stage,t.id,indices[j])]=dict(source_last_frame=t.last_seen,source_recent=[(int(ff),b.tolist()) for ff,b,_ in t.history[-2:]],gallery_frame=when,gallery_box=gh[1].tolist() if gh is not None else None,learned_edge=learned,alpha=float(details['alpha'][i,j]) if details is not None and learned else None,delta=float(details['delta'][i,j]) if details is not None and learned else 0.)
   return observe
  for arm in p['arms']:
   gate='selective' if arm in ['selective_only','fixed_selective','adaptive_selective'] else 'baseline';kind='adaptive' if arm.startswith('adaptive') else 'fixed' if arm.startswith('fixed') else None;model=models[kind] if kind else None;predict=scorer(model) if model is not None else fn;kw=dict(max_low_gap=15 if gate=='selective' else 4,gate_mode=gate)
   ts[arm]=Tracker(fps,'Learned',predict,observer=observer(arm,model),**kw);plains[arm]=(original if arm=='control' else Tracker)(fps,'Learned',predict,**kw)
  scaler=json.loads((c.OUT/'scaler.json').read_text());zero=Fusion(base,scaler,True).eval().requires_grad_(False);zs={mode:Tracker(fps,'Learned',scorer(zero),max_low_gap=15 if mode=='selective_only' else 4,gate_mode='selective' if mode=='selective_only' else 'baseline') for mode in ['control','selective_only']};exports={a:[] for a in p['arms']}
  for f in range(1,e['info']['validation_frames']+1):
   a,b=z['offsets'][f-1:f+1];d=np.asarray(z['boxes'][a:b],float);v=z['reid'][a:b];current={}
   for arm,t in ts.items():
    snaps[arm].clear();start=len(t.events);out=np.asarray(t.update(d,v),float);ref=np.asarray(plains[arm].update(d,v),float);assert out.shape==ref.shape and out.tobytes()==ref.tobytes();current[arm]=out;exports[arm].extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in out])
    for ev in t.events[start:]:
     if ev['stage']=='birth' or ev.get('elapsed',1)<=1:continue
     ss=snaps[arm][(ev['stage'],ev['track_id'],ev['det_index'])];oo=[own(ff,box) for ff,box in ss['source_recent']];go=own(ss['gallery_frame'],ss['gallery_box']) if ss['gallery_frame'] is not None and ss['gallery_box'] is not None else None;source=oo[0] if len(oo)==2 and oo[0] is not None and oo[0]==oo[1]==go else None;target=own(f,d[ev['det_index'],:4]);label='uncertain' if source is None or target is None else 'same_person' if source==target else 'wrong_person';recoveries.append(dict(seed=seed,sequence=scene,variant=f'{arm}_s{seed}',frame=f,original_frame=e['info']['first_original_frame']+f-1,track_id=ev['track_id'],stage=ev['stage'],gap=ev['elapsed']-1,IoU=ev['IoU'],det_box=d[ev['det_index'],:4].tolist(),det_score=float(d[ev['det_index'],4]),**ss,source_owners=oo,gallery_owner=go,source_GT=source,target_GT=target,identity_label=label))
   for arm,t in zs.items():
    out=np.asarray(t.update(d,v),float);assert out.shape==current[arm].shape and out.tobytes()==current[arm].tobytes(),'Nonzero initialization effect'
  archive=np.loadtxt(e['reference_prediction'],delimiter=',',ndmin=2);assert np.asarray(exports['control']).shape==archive.shape and np.asarray(exports['control']).tobytes()==archive.tobytes();assert all(torch.equal(v,before[a][k]) for a,m in dict(base=base,**models).items() for k,v in m.state_dict().items())
  for arm,t in ts.items():
   target=c.OUT/'tracking/validation_development_half/MOT17/trackers'/f'{arm}_s{seed}'/'data'/f'{scene}.txt';target.parent.mkdir(parents=True,exist_ok=True)
   with target.open('w',newline='') as h:csv.writer(h).writerows(exports[arm])
   c.save(target.with_suffix('.json'),dict(prediction_sha256=c.sha(target),cache_sha256=e['cache_sha256'],GT_runtime=False,added_edges=sum(x['added_edges'] for x in t.gate_stats)));print('REPLAY',seed,scene,arm,flush=True)
  for (arm,stage,gap),st in stats.items():alpha_rows.append(dict(seed=seed,sequence=scene,variant=f'{arm}_s{seed}',stage=stage,gap_bucket=gap,edges=st['edges'],mean_alpha=st['alpha_sum']/st['edges'] if st['edges'] else None,mean_delta=st['delta_sum']/st['edges'] if st['edges'] else None))
  checks.append(dict(seed=seed,sequence=scene,frames=e['info']['validation_frames'],original_E4_archive_exact=True,all6_observer_plain_exact=True,zero_fusion_original_and_selective_exact=True,all_weights_unchanged=True))
 c.save(c.OUT/'replay_checks.json',checks);c.save(c.OUT/'recovery_snapshots.json',recoveries);c.write(c.OUT/'alpha_by_gap.csv',alpha_rows);print('REPLAYS COMPLETE',flush=True)
if __name__=='__main__':main()
