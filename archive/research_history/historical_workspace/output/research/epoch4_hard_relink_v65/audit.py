"""Post-hoc actual relink source/target labels plus native output status."""
import common as c
import torch,numpy as np,csv,json,collections
from relink_tracker import Tracker
from network import load,scorer
def main():
 p=c.prepare();c.lock_code('audit',['audit.py']);torch.set_num_threads(1);owner=c.module('v64_offline_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;phase='validation_development_half';metricroot=c.OUT/'tracking'/phase
 with (metricroot/'CLEAR_matches.csv').open() as h:matches=list(csv.DictReader(h))
 hits={(r['variant'],r['sequence'],int(r['frame']),int(r['track_id'])):r for r in matches};native=c.module('v64_native_audit',c.ROOT/'moderate_hard_pilot_v46/native_metrics.py');cls,_=native.modules();allrows=[];checks=[]
 for e in p['inputs']:
  seed=e['seed'];scene=e['sequence'];first=e['info']['first_original_frame'];frames=e['info']['validation_frames'];gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==first+f-1] for f in range(1,frames+1)};owned={}
  def own(f,b):
   key=(int(f),np.asarray(b,np.float64).tobytes())
   if key not in owned:owned[key]=owner(b,gg[int(f)])
   return owned[key]
  with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
  base,_=load(next(x['path'] for x in p['rank_models'] if x['seed']==seed));normal=scorer(base)
  for arm in p['arms'][1:]:
   method=f'{arm}_s{seed}';m=base if arm=='candidate_frozen' else load(c.V64/'results/models/learned_relink'/f's{seed}'/'best.pt')[0] if arm=='previous_v64' else load(c.OUT/'models'/arm/f's{seed}'/'best.pt')[0];predict=scorer(m);before={k:v.clone() for k,v in m.state_dict().items()};cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(c.ROOT/'selective_gap_gate_v48/results/evaluation_GT'),TRACKERS_FOLDER=str(metricroot/'MOT17/trackers'),TRACKERS_TO_EVAL=[method],BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={scene:frames});ds=cls(cfg);nd=ds.get_preprocessed_seq_data(ds.get_raw_seq_data(method,scene),'pedestrian');snaps={}
   def observe(frame,stage,pool,indices,pf,qf,mask,prior,allowed,gallery):
    if stage!='relink':return
    dp,dq=predict(pf,qf)
    for i,t in enumerate(pool):
     when=gallery[t.id][2];gh=next((h for h in t.history if h[0]==when),None)
     for j in np.flatnonzero(mask[i]):
      snaps[(t.id,indices[j])]=dict(source_last_seen=t.last_seen,source_recent=[(int(f),b.tolist()) for f,b,_ in t.history[-2:]],gallery_frame=when,gallery_box=gh[1].tolist() if gh is not None else None,EMA_cosine=float(pf[i,j,0]),last_high_cosine=float(pf[i,j,1]),prior=float(prior[i,j]),pair_correction=float(dp[i,j]),no_match_score=float(dq[i]),net_reward=float(prior[i,j]+dp[i,j]-dq[i]))
   t=Tracker(e['info']['fps'],'Learned',normal,observer=observe,max_low_gap=4,relink_enabled=True,relink_scorer=predict);exports=[]
   for f in range(1,frames+1):
    snaps.clear();a,b=z['offsets'][f-1:f+1];d=z['boxes'][a:b];start=len(t.events);out=t.update(d,z['reid'][a:b]);exports.extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in out]);valid_ids=set(int(i) for i in nd['original_tracker_ids'][f-1])
    for event in t.events[start:]:
     if event['stage']!='relink':continue
     tid=event['track_id'];k=event['det_index'];ss=snaps[(tid,k)];pastowners=[own(ff,bb) for ff,bb in ss['source_recent']];gallery_owner=own(ss['gallery_frame'],ss['gallery_box']) if ss['gallery_box'] is not None else None;strict=pastowners[0] if len(pastowners)==2 and pastowners[0] is not None and pastowners[0]==pastowners[1]==gallery_owner else None;target=own(f,d[k,:4]);label='uncertain' if strict is None or target is None else 'same_person' if strict==target else 'wrong_person';hit=hits.get((method,scene,f,tid));status='evaluated_TP' if hit is not None else 'evaluated_FP' if tid in valid_ids else 'ignored';allrows.append(dict(seed=seed,sequence=scene,variant=method,frame=f,original_frame=first+f-1,track_id=tid,det_index=k,det_box=d[k,:4].tolist(),det_score=float(d[k,4]),gap=event['elapsed']-1,IoU=event['IoU'],**ss,source_recent_owners=pastowners,gallery_owner=gallery_owner,strict_source_GT=strict,target_GT=target,identity_label=label,native_status=status,native_GT=int(hit['gt_id']) if hit is not None else None,native_IDSW=hit['IDSW']=='True' if hit is not None else False))
   archived=np.loadtxt(metricroot/'MOT17/trackers'/method/'data'/f'{scene}.txt',delimiter=',',ndmin=2);actual=np.asarray(exports,float);assert actual.shape==archived.shape and actual.tobytes()==archived.tobytes();assert all(torch.equal(v,before[k]) for k,v in m.state_dict().items());checks.append(dict(seed=seed,sequence=scene,arm=arm,observer_archive_exact=True,model_unchanged=True));print('AUDIT',seed,scene,arm,flush=True)
 c.save(c.OUT/'relink_audit.json',allrows);c.write(c.OUT/'relink_audit.csv',allrows);c.save(c.OUT/'audit_checks.json',checks);summary={}
 for arm in p['arms'][1:]:
  rr=[r for r in allrows if r['variant'].startswith(arm+'_s')];summary[arm]=dict(events=len(rr),native_status=dict(collections.Counter(r['native_status'] for r in rr)),identity_label=dict(collections.Counter(r['identity_label'] for r in rr)),promotion_frame_IDSW=sum(r['native_IDSW'] for r in rr),gap=dict(collections.Counter(str(r['gap']) for r in rr)))
 c.save(c.OUT/'audit_summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
