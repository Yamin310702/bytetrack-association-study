"""EMA-only causal TRAIN replay. GT is not used by inference or memory."""
import common124 as c
import json,csv,time
import numpy as np,torch,cv2
from model82 import load as loadbase
from infer82 import letterbox,decode,corrections
from fusion import load as loadrank,scorer
from model95 import load
from features96 import Stream as OriginalStream
from tracker84 import Tracker as OriginalTracker
from decoder96 import Decoder,snapshot,export
from tracker124 import Tracker
from stream124 import Stream
from ema124 import Rate
def main():
 p=c.verify();assert not (c.OUT/'forward_started.json').exists();c.save(c.OUT/'forward_started.json',dict(plan_sha256=c.sha(c.OUT/'plan.json'),GT_memory_inputs=False))
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1)
 base,_=loadbase(p['checkpoint']);rank,_=loadrank(p['rank_checkpoint']);fn=scorer(rank);fixed=[{k:v.clone() for k,v in m.state_dict().items()} for m in [base,rank]]
 arms={'control':None}|p['configs'];methods=['V82']+[f'{a}_s{s}' for a in arms for s in p['seeds']];checks=[];files=[];layout={};stats=[];memory_deltas=[];clock=time.perf_counter()
 for seq in p['scenes']:
  inp=next(x for x in p['inputs'] if x['sequence']==seq);fps=inp['info']['fps'];N=p['train_end'][seq];layout[seq]=dict(validation_frames=N,first_original_frame=1)
  with np.load(next(x['path'] for x in p['cache'] if x['scene']==seq)) as z:off=z['offsets'][:N+1].copy();dd=z['boxes'][:off[-1]].copy();vv=z['reid'][:off[-1]].copy()
  nets={s:load(next(x['path'] for x in p['models'] if x['seed']==s and x['scene']==seq))[0] for s in p['seeds']};states={s:{k:v.clone() for k,v in m.state_dict().items()} for s,m in nets.items()}
  ts={a:(OriginalTracker if a=='control' else Tracker)(fps,'Learned',fn,max_low_gap=4,gate_mode='baseline') for a in arms};streams={a:(OriginalStream if a=='control' else Stream)(fps) for a in arms};rates={a:Rate(cfg) for a,cfg in p['configs'].items()};decs={a:Decoder(nets,{s:p['biases'][str(s)] for s in p['seeds']}) for a in arms};capture={a:{} for a in arms};rows={m:[] for m in methods};maps={};sync_checks=0;noop_gallery_checks=0
  for arm,t in ts.items():
   if arm!='control':t.ema_beta=rates[arm].beta;streams[arm].ema_beta=rates[arm].beta
   def observe(tt,stage,pool,indices,ov,pred,d,v,reward,allowed,arm=arm):
    if stage=='high':capture[arm]['high']=dict(ids=[q.id for q in pool],predictions=np.array([pred[q.id] for q in pool]))
    return reward,allowed
   t.memory_policy=observe
  for f in range(1,N+1):
   _,x,tr=letterbox(c.Path(inp['images'])/f'{f:06d}.jpg');lo,hi=off[f-1:f+1];d=dd[lo:hi];vec=vv[lo:hi]
   for rate in rates.values():rate.prepare(d)
   with torch.inference_mode():
    raw=base.detector(x);feature=base.features[0].detach().clone();assert np.array_equal(decode(raw,tr),d),(seq,f,'YOLO cache mismatch')
    order=list(arms);shift=f%len(order);order=order[shift:]+order[:shift]
    for arm in order:
     t=ts[arm];st=streams[arm];centres,_=corrections(base,t,maps,feature,tr,fps);pre=[snapshot(q) for q in t.tracks];prior={tid:g[0].copy() for tid,g in t.gallery.items()};capture[arm].clear();out=np.asarray(t.update(d,vec,centres)).reshape(-1,7);events=[dict(e) for e in t.events]
     if arm!='control':
      logs=rates[arm].stats(events,set(prior),vec);stats.extend(dict(scene=seq,arm=arm,**r) for r in logs)
      for e in events:
       tid=e['track_id'];k=e['det_index']
       if e['stage'] in ['low','recovery']:
        assert (tid not in prior and tid not in t.gallery) or (tid in prior and np.array_equal(prior[tid],t.gallery[tid][0])),(seq,f,arm,'low wrote EMA')
     fr=dict(frame=f,pre=pre,outputs=out,events=events);qs=st.queries(fr,capture[arm].get('high'),d,vec);public=decs[arm].apply(f,out,qs)
     for s,result in public.items():rows[f'{arm}_s{s}'].extend(export(result))
     if arm=='control':rows['V82'].extend(export(out))
     st.step(events,d,vec)
     assert set(t.gallery)==set(st.gallery),(seq,f,arm,'gallery key mismatch')
     for tid,g in t.gallery.items():assert g[0].tobytes()==st.gallery[tid]['ema'].tobytes(),(seq,f,arm,tid,'early and relink EMA disagree')
     sync_checks+=1;t.events=[]
    # Identical control/no-op trajectories must have identical stored vectors.
    aa=ts['control'].gallery;bb=ts['noop_b010'].gallery;assert set(aa)==set(bb)
    for tid in aa:assert aa[tid][0].tobytes()==bb[tid][0].tobytes(),(seq,f,tid,'no-op gallery drift')
    noop_gallery_checks+=1
    for arm in p['configs']:
     same=set(ts[arm].gallery)&set(aa);diff=sum(not np.array_equal(ts[arm].gallery[tid][0],aa[tid][0]) for tid in same);memory_deltas.append(dict(scene=seq,arm=arm,frame=f,shared_raw_IDs=len(same),EMA_vectors_different=diff,warning='Aftertrajectorydivergence,sameintegerIDdoesnotguaranteesameperson;descriptiveonly'))
    maps[f]=feature;maps={ff:vf for ff,vf in maps.items() if f-ff<=5}
   if f%100==0:print('V124 TRAIN',seq,f,'/',N,round(time.perf_counter()-clock,1),'s',flush=True)
  exact=0
  for method,rr in rows.items():
   path=c.OUT/'tracking/train/MOT17/trackers'/method/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),GT_memory_inputs=False,original_two_stage_priority=True,EMA_only=True));files.append(dict(path=str(path),sha256=c.sha(path)))
   if method=='V82' or method.startswith('control_') or method.startswith('noop_b010_'):
    name=method.replace('control_','V95_').replace('noop_b010_','V95_');old=np.loadtxt(c.ROOT/'memory_spacing_v119/results/tracking/train/MOT17/trackers'/name/'data'/f'{seq}.txt',delimiter=',',ndmin=2);got=np.asarray(rr);assert old.shape==got.shape and old.tobytes()==got.tobytes(),(seq,method,'control/noop mismatch');exact+=1
  for arm,dec in decs.items():c.save(c.OUT/'decoder_actions'/arm/f'{seq}.json',dict(actions=dec.actions,decisions=dec.decisions,collisions=dec.collisions))
  assert all(all(torch.equal(v,states[s][k]) for k,v in m.state_dict().items()) for s,m in nets.items())
  checks.append(dict(scene=seq,frames=N,control_noop7_prediction_arrays_byte_exact=exact==7,tracker_stream_ema_sync_checks=sync_checks,noop_gallery_all_frames_exact=noop_gallery_checks==N,YOLO_all_frames_exact=True,OSNet_cached_unchanged=True,no_low_recovery_EMA_writes=True,own_causal_motion_for_each_arm=True));c.save(c.OUT/'partial_forward.json',dict(files=files,checks=checks));c.write(c.OUT/'EMA_events.csv',stats);c.write(c.OUT/'EMA_difference_diagnostic.csv',memory_deltas);print('V124 COMPLETE SEQUENCE',checks[-1],flush=True)
 assert all(all(torch.equal(v,st[k]) for k,v in m.state_dict().items()) for m,st in zip([base,rank],fixed))
 c.save(c.OUT/'layout.json',layout);c.save(c.OUT/'methods.json',methods);c.save(c.OUT/'forward_complete.json',dict(files=files,checks=checks,weights_buffers_unchanged=True,GT_memory_inputs=False,seconds=time.perf_counter()-clock));c.verify()
if __name__=='__main__':main()
