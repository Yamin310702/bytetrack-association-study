"""Closed-loop, GT-assisted diagnostic. Never use this tracker in deployment."""
import common121 as c
import json,csv,configparser,collections,time
import numpy as np,torch,cv2
from scipy.optimize import linear_sum_assignment
from model82 import load as loadbase
from infer82 import letterbox,decode,corrections
from fusion import load as loadrank,scorer
from features96 import Stream
from decoder96 import Decoder,snapshot,export
from model95 import load
from assignment import iou_matrix
from oracle_tracker121 import Tracker

class ClearHistory:
 """Same continuity preference and empty-frame behavior as native CLEAR."""
 def __init__(self):self.last_public={};self.last_raw={};self.previous={};self.hits=[]
 def step(self,f,gt,raw,public):
  assert len(raw)==len(public)
  if not len(gt) or not len(public):return []
  gids=gt[:,1].astype(int);tids=public[:,1].astype(int)
  ov=iou_matrix(gt[:,2:6],public[:,2:6]);score=ov+1000*np.array([[self.previous.get(int(g),-1)==int(t) for t in tids] for g in gids])
  score[ov<.5-np.finfo(float).eps]=0
  a,b=linear_sum_assignment(-score);keep=score[a,b]>np.finfo(float).eps;a,b=a[keep],b[keep]
  self.previous={};rows=[]
  for i,j in zip(a,b):
   g=int(gids[i]);tid=int(tids[j]);sw=g in self.last_public and self.last_public[g]!=tid
   r=dict(frame=f,track_id=tid,gt_id=g,IoU=float(ov[i,j]),IDSW=bool(sw))
   rows.append(r);self.last_public[g]=tid;self.last_raw[g]=int(raw[j,1]);self.previous[g]=tid
  self.hits.extend(rows);return rows

def detection_owners(gt,d):
 if not len(gt) or not len(d):return {}
 ov=iou_matrix(gt[:,2:6],d[:,:4]);score=ov.copy();score[ov<.5-np.finfo(float).eps]=0
 a,b=linear_sum_assignment(-score)
 return {int(gt[i,1]):int(j) for i,j in zip(a,b) if score[i,j]>np.finfo(float).eps}

def main():
 p=c.verify();v=c.previous.parent.parent;vp=v.verify();start=time.perf_counter()
 assert not (c.OUT/'forward_started.json').exists(),'Successful/failed replay locks must not be deleted.'
 c.save(c.OUT/'forward_started.json',dict(plan_sha256=c.sha(c.OUT/'plan.json'),GT_runtime_oracle_arms=True,GT_never_affects_control=True))
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1)
 base,_=loadbase(vp['checkpoint']);rank,_=loadrank(vp['rank_checkpoint']);fn=scorer(rank)
 modelrow=next(r for r in vp['models'] if r['seed']==p['primary_seed']);net,_=load(modelrow['path']);seed=p['primary_seed']
 states=[{k:x.clone() for k,x in m.state_dict().items()} for m in [base,rank,net]]
 refs=collections.defaultdict(list)
 with (c.previous.parent.OUT/'tracking/external/CLEAR_matches.csv').open() as h:
  for r in csv.DictReader(h):
   if r['variant']==f'V95_s{seed}':refs[(r['sequence'],int(r['frame']))].append(r)
 checks=[];files=[];event_rows=[];oracle_logs=[];layout={}
 for seq in p['selected']:
  root=c.Path(vp['data_root'])/'train'/seq;cfg=configparser.ConfigParser();cfg.read(root/'seqinfo.ini');N=int(cfg['Sequence']['seqLength']);fps=int(cfg['Sequence']['frameRate'])
  layout[seq]=dict(validation_frames=N,first_original_frame=1)
  gt=np.loadtxt(root/'gt/gt.txt',delimiter=',',ndmin=2);gt=gt[gt[:,6]!=0].copy();gt[:,4:6]+=gt[:,2:4]
  gtframes={f:gt[gt[:,0]==f,:6] for f in range(1,N+1)}
  targets=collections.defaultdict(list)
  for r in p['cases']:
   if r['sequence']==seq:targets[r['frame']].append(r)
  ts={m:Tracker(fps,'Learned',fn,max_low_gap=4,gate_mode='baseline') for m in p['methods']}
  streams={m:Stream(fps) for m in ts};decs={m:Decoder({seed:net},{seed:modelrow['bias']}) for m in ts};hist={m:ClearHistory() for m in ts};capture={m:{} for m in ts}
  for method,t in ts.items():
   t.oracle_mode={'GT_gate_only':'gate','GT_forced_live':'force'}.get(method);t.oracle_pairs=[];t.oracle_log=[]
   def observe(tt,stage,pool,indices,ov,pred,d,vv,reward,allowed,method=method):
    if stage=='high':capture[method]['high']=dict(ids=[q.id for q in pool],predictions=np.array([pred[q.id] for q in pool]))
    return reward,allowed
   t.memory_policy=observe
  with np.load(v.OUT/'cache'/f'{seq}.npz') as z:dd=z['boxes'].copy();vv=z['reid'].copy();off=z['offsets'].copy()
  rows={m:[] for m in ts};maps={};baseline_hits=0;baseline_switches=0
  for f in range(1,N+1):
   _,x,tr=letterbox(root/'img1'/f'{f:08d}.jpg');lo,hi=off[f-1:f+1];d=dd[lo:hi];vec=vv[lo:hi];g=gtframes[f];owners=detection_owners(g,d) if f in targets else {}
   with torch.inference_mode():
    raw=base.detector(x);feature=base.features[0].detach().clone();assert np.array_equal(decode(raw,tr),d),(seq,f,'YOLO cache mismatch')
    for method,t in ts.items():
     t.oracle_pairs=[];requests=[]
     if f in targets:
      for event in sorted(targets[f],key=lambda r:r['GT']):
       gid=event['GT'];tid=hist[method].last_raw.get(gid);k=owners.get(gid)
       live=next((q for q in t.tracks if q.id==tid and q.confirmed and f-q.last_seen-1<=t.config.max_missed),None)
       request=dict(sequence=seq,variant=method,frame=f,GT=gid,source_raw=tid,source_public=hist[method].last_public.get(gid),det=k,live_source=live is not None,status='no_prior_source' if tid is None else ('no_detection' if k is None else ('expired_source' if live is None else 'eligible_live_pair')))
       if tid is not None and k is not None and live is not None:t.oracle_pairs.append((tid,k,gid))
       requests.append(request)
     centres,_=corrections(base,t,maps,feature,tr,fps);pre=[snapshot(q) for q in t.tracks];capture[method].clear()
     out=np.asarray(t.update(d,vec,centres)).reshape(-1,7);events=[dict(e) for e in t.events];fr=dict(frame=f,pre=pre,outputs=out,events=events)
     queries=streams[method].queries(fr,capture[method].get('high'),d,vec);public=decs[method].apply(f,out,queries)[seed]
     rows[method].extend(export(public));hits=hist[method].step(f,g,out,public);streams[method].step(events,d,vec);t.events=[]
     if method=='V95_control':
      ref=refs.get((seq,f),[]);assert len(hits)==len(ref),(seq,f,'CLEAR match count',len(hits),len(ref))
      for got,want in zip(hits,ref):
       assert (got['track_id'],got['gt_id'],got['IDSW'])==(int(want['track_id']),int(want['gt_id']),want['IDSW']=='True'),(seq,f,got,want)
       assert abs(got['IoU']-float(want['IoU']))<1e-12
      baseline_hits+=len(hits);baseline_switches+=sum(r['IDSW'] for r in hits)
     bygt={r['gt_id']:r for r in hits}
     for r in requests:
      hit=bygt.get(r['GT']);r.update(matched=hit is not None,IDSW=hit['IDSW'] if hit else None,output_ID=hit['track_id'] if hit else None)
      event_rows.append(r)
    maps[f]=feature;maps={ff:vf for ff,vf in maps.items() if f-ff<=5}
   if f%100==0:print('ORACLE REPLAY',seq,f,'/',N,round(time.perf_counter()-start,1),'s',flush=True)
  expected=np.loadtxt(v.OUT/'tracking/external/MOT17/trackers'/f'V95_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);got=np.asarray(rows['V95_control']);assert got.shape==expected.shape and got.tobytes()==expected.tobytes(),(seq,'no-op copy changed baseline')
  old=json.loads((v.OUT/'decisions'/f'{seq}.json').read_text())
  for key in ['actions','decisions','collisions']:
   assert getattr(decs['V95_control'],key)==[r for r in old[key] if r['seed']==seed],(seq,key)
  for method,rr in rows.items():
   target=c.OUT/'tracking/oracle/MOT17/trackers'/method/'data'/f'{seq}.txt';target.parent.mkdir(parents=True,exist_ok=True)
   with target.open('w',newline='') as h:csv.writer(h).writerows(rr)
   c.save(target.with_suffix('.json'),dict(prediction_sha256=c.sha(target),GT_assisted=method!='V95_control',not_deployable=method!='V95_control'))
   files.append(dict(path=str(target),sha256=c.sha(target)))
   c.write(c.OUT/'incremental_matches'/method/f'{seq}.csv',[dict(sequence=seq,variant=method,**r) for r in hist[method].hits])
   oracle_logs.extend(dict(sequence=seq,variant=method,**r) for r in ts[method].oracle_log)
   c.save(c.OUT/'decoder_decisions'/method/f'{seq}.json',dict(actions=decs[method].actions,collisions=decs[method].collisions,decisions=decs[method].decisions))
  checks.append(dict(sequence=seq,frames=N,control_predictions_byte_exact=True,control_CLEAR_all_matches_IDSW_exact=True,control_alias_actions_decisions_collisions_exact=True,control_matches=baseline_hits,control_IDSW=baseline_switches,YOLO_all_frames_exact=True,OSNet_cached_unchanged=True,all_arms_own_history_motion=True))
  c.save(c.OUT/'partial_forward.json',dict(checks=checks,files=files));c.write(c.OUT/'target_events.csv',event_rows);c.write(c.OUT/'oracle_actions.csv',oracle_logs);print('COMPLETE SEQUENCE',seq,checks[-1],flush=True)
 assert all(all(torch.equal(x,st[k]) for k,x in m.state_dict().items()) for m,st in zip([base,rank,net],states))
 c.save(c.OUT/'layout.json',layout);c.save(c.OUT/'forward_complete.json',dict(selected=p['selected'],methods=p['methods'],files=files,checks=checks,weights_and_buffers_unchanged=True,seconds=time.perf_counter()-start));c.verify()

if __name__=='__main__':main()
