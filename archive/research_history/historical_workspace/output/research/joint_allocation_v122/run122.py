"""Fresh causal TRAIN-prefix replay; no GT read by the association policy."""
import common122 as c
import json,csv,gzip,pickle,time,copy
import numpy as np,torch,cv2
from model82 import load as loadbase
from infer82 import letterbox,decode,corrections
from fusion import load as loadrank,scorer
from model95 import load
from features96 import Stream
from decoder96 import Decoder,snapshot,export
from tracker122 import Tracker
from tracker84 import Tracker as Original

def main():
 p=c.verify();assert not (c.OUT/'forward_started.json').exists()
 c.save(c.OUT/'forward_started.json',dict(plan_sha256=c.sha(c.OUT/'plan.json'),GT_runtime=False))
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1)
 base,_=loadbase(p['checkpoint']);rank,_=loadrank(p['rank_checkpoint']);fn=scorer(rank);fixed=[{k:v.clone() for k,v in m.state_dict().items()} for m in [base,rank]]
 arms={'control':None}|p['margins'];methods=['V82']+[f'{a}_s{s}' for a in arms for s in p['seeds']]
 checks=[];manifest=[];layout={};frame_stats=[];times=[];alias_actions=[];all_collisions=[];started=time.perf_counter()
 for seq in p['scenes']:
  inp=next(r for r in p['inputs'] if r['sequence']==seq);fps=inp['info']['fps'];N=p['train_end'][seq];layout[seq]=dict(validation_frames=N,first_original_frame=1)
  cp=next(r['path'] for r in p['cache'] if r['scene']==seq)
  with np.load(cp) as z:off=z['offsets'][:N+1].copy();dd=z['boxes'][:off[-1]].copy();vv=z['reid'][:off[-1]].copy()
  nets={s:load(next(r['path'] for r in p['models'] if r['seed']==s and r['scene']==seq))[0] for s in p['seeds']};states={s:{k:v.clone() for k,v in m.state_dict().items()} for s,m in nets.items()}
  ts={a:Tracker(fps,'Learned',fn,max_low_gap=4,gate_mode='baseline') for a in arms};streams={a:Stream(fps) for a in arms};decs={a:Decoder(nets,{s:p['biases'][str(s)] for s in p['seeds']}) for a in arms};capture={a:{} for a in arms};rows={m:[] for m in methods};maps={};planner_probes=0
  for arm,t in ts.items():
   t.joint_margin=arms[arm];t.joint_logs=[];t.last_joint_debug=None;t.last_baseline_plan=[]
   def observe(tt,stage,pool,indices,ov,pred,d,v,reward,allowed,arm=arm):
    if stage=='high':capture[arm]['high']=dict(ids=[q.id for q in pool],predictions=np.array([pred[q.id] for q in pool]))
    return reward,allowed
   t.memory_policy=observe
  debug=c.OUT/'changed_decisions'/f'{seq}.pkl.gz';debug.parent.mkdir(parents=True,exist_ok=True)
  with gzip.open(debug,'wb',compresslevel=2) as dh:
   for f in range(1,N+1):
    tick=time.perf_counter();_,x,tr=letterbox(c.Path(inp['images'])/f'{f:06d}.jpg');prep=time.perf_counter()-tick;lo,hi=off[f-1:f+1];d=dd[lo:hi];vec=vv[lo:hi]
    with torch.inference_mode():
     tick=time.perf_counter();raw=base.detector(x);feature=base.features[0].detach().clone();forward=time.perf_counter()-tick;assert np.array_equal(decode(raw,tr),d),(seq,f,'YOLO cache mismatch')
     order=list(arms);shift=f%len(order);order=order[shift:]+order[:shift]
     for arm in order:
      t=ts[arm];tick=time.perf_counter();centres,_=corrections(base,t,maps,feature,tr,fps);motion=time.perf_counter()-tick
      probe=arm!='control' and (f==1 or f%100==0 or f==N)
      expected=None
      if probe:
       shadow=copy.deepcopy(t);shadow.events=[];Original.update(shadow,d,vec,centres)
       expected={(e['track_id'],e['det_index'],e['stage']) for e in shadow.events if e['stage'] in ['high','low','recovery']}
      pre=[snapshot(q) for q in t.tracks];capture[arm].clear();tick=time.perf_counter();out=np.asarray(t.update(d,vec,centres)).reshape(-1,7);tracking=time.perf_counter()-tick
      if expected is not None:
       got={(tid,k,name) for tid,k,name,ov in t.last_baseline_plan};assert got==expected,(seq,f,arm,'incumbent planner mismatch',got,expected);planner_probes+=1
      events=[dict(e) for e in t.events];fr=dict(frame=f,pre=pre,outputs=out,events=events)
      tick=time.perf_counter();qs=streams[arm].queries(fr,capture[arm].get('high'),d,vec);public=decs[arm].apply(f,out,qs);streams[arm].step(events,d,vec);relink=time.perf_counter()-tick
      for seed,result in public.items():rows[f'{arm}_s{seed}'].extend(export(result))
      if arm=='control':rows['V82'].extend(export(out))
      if t.last_joint_debug is not None and arm!='control':pickle.dump(dict(scene=seq,arm=arm,**t.last_joint_debug,events=events),dh,protocol=5)
      times.append(dict(scene=seq,frame=f,arm=arm,in_summary=f>10 and not probe,planner_probe=probe,shared_imageprep_ms=prep*1000,shared_YOLO_ms=forward*1000,motion_ms=motion*1000,tracking_with_planner_ms=tracking*1000,three_seed_relink_ms=relink*1000))
      t.events=[]
     maps[f]=feature;maps={ff:vf for ff,vf in maps.items() if f-ff<=5}
    if f%100==0:print('V122 TRAIN REPLAY',seq,f,'/',N,round(time.perf_counter()-started,1),'s',flush=True)
  control_exact=0
  for method,rr in rows.items():
   path=c.OUT/'tracking/train/MOT17/trackers'/method/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),GT_runtime=False,joint_policy=not(method=='V82' or method.startswith('control_'))));manifest.append(dict(path=str(path),sha256=c.sha(path)))
   if method=='V82' or method.startswith('control_'):
    name=method if method=='V82' else method.replace('control_','V95_');ref=c.ROOT/'memory_spacing_v119/results/tracking/train/MOT17/trackers'/name/'data'/f'{seq}.txt';old=np.loadtxt(ref,delimiter=',',ndmin=2);new=np.asarray(rr);assert old.shape==new.shape and old.tobytes()==new.tobytes(),(seq,method,'baseline changed');control_exact+=1
  for arm,t in ts.items():
   frame_stats.extend(dict(scene=seq,arm=arm,**r) for r in t.joint_logs)
   alias_actions.extend(dict(scene=seq,arm=arm,**r) for r in decs[arm].actions);all_collisions.extend(dict(scene=seq,arm=arm,**r) for r in decs[arm].collisions)
  assert all(all(torch.equal(x,states[s][k]) for k,x in m.state_dict().items()) for s,m in nets.items())
  checks.append(dict(scene=seq,frames=N,all_YOLO_frames_exact=True,cached_OSNet_unchanged=True,control4_prediction_arrays_byte_exact=control_exact==4,incumbent_planner_independent_probes=planner_probes,each_arm_own_causal_motion_history=True,no_GT_runtime=True))
  c.save(c.OUT/'partial_forward.json',dict(checks=checks,files=manifest));c.write(c.OUT/'joint_frame_stats.csv',frame_stats);c.write(c.OUT/'runtime.csv',times);c.save(c.OUT/'alias_actions.json',alias_actions);c.save(c.OUT/'alias_collisions.json',all_collisions);print('V122 SEQUENCE DONE',checks[-1],flush=True)
 assert all(all(torch.equal(x,st[k]) for k,x in m.state_dict().items()) for m,st in zip([base,rank],fixed))
 c.save(c.OUT/'layout.json',layout);c.save(c.OUT/'methods.json',methods);c.save(c.OUT/'forward_complete.json',dict(files=manifest,checks=checks,weights_buffers_unchanged=True,GT_runtime=False,seconds=time.perf_counter()-started));c.verify()
if __name__=='__main__':main()
