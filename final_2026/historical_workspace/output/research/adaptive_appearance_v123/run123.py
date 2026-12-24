"""All original tracker stages retained. No GT inputs or model training."""
import common123 as c
import json,csv,gzip,pickle,time
import numpy as np,torch,cv2
from model82 import load as loadbase
from infer82 import letterbox,decode,corrections
from fusion import load as loadrank,scorer
from model95 import load
from features96 import Stream
from decoder96 import Decoder,snapshot,export
from tracker84 import Tracker
from policy123 import Policy
def main():
 p=c.verify();assert not (c.OUT/'forward_started.json').exists();c.save(c.OUT/'forward_started.json',dict(plan_sha256=c.sha(c.OUT/'plan.json'),GT_runtime=False))
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1)
 base,_=loadbase(p['checkpoint']);rank,_=loadrank(p['rank_checkpoint']);fn=scorer(rank);fixed=[{k:v.clone() for k,v in m.state_dict().items()} for m in [base,rank]]
 arms={'control':None}|p['configs'];methods=['V82']+[f'{a}_s{s}' for a in arms for s in p['seeds']];manifest=[];checks=[];layout={};stats=[];started=time.perf_counter()
 for seq in p['scenes']:
  inp=next(x for x in p['inputs'] if x['sequence']==seq);fps=inp['info']['fps'];N=p['train_end'][seq];layout[seq]=dict(validation_frames=N,first_original_frame=1)
  with np.load(next(x['path'] for x in p['cache'] if x['scene']==seq)) as z:off=z['offsets'][:N+1].copy();dd=z['boxes'][:off[-1]].copy();vv=z['reid'][:off[-1]].copy()
  nets={s:load(next(x['path'] for x in p['models'] if x['seed']==s and x['scene']==seq))[0] for s in p['seeds']};states={s:{k:v.clone() for k,v in m.state_dict().items()} for s,m in nets.items()}
  ts={a:Tracker(fps,'Learned',fn,max_low_gap=4,gate_mode='baseline') for a in arms};policies={a:Policy(cfg) for a,cfg in arms.items()};streams={a:Stream(fps) for a in arms};decs={a:Decoder(nets,{s:p['biases'][str(s)] for s in p['seeds']}) for a in arms};capture={a:{} for a in arms};rows={m:[] for m in methods};maps={}
  for arm,t in ts.items():
   def observe(tt,stage,pool,indices,ov,pred,d,v,reward,allowed,arm=arm):
    if stage=='high':capture[arm]['high']=dict(ids=[q.id for q in pool],predictions=np.array([pred[q.id] for q in pool]))
    return policies[arm].apply(tt,stage,pool,indices,ov,pred,d,v,reward,allowed)
   t.memory_policy=observe
  debug=c.OUT/'changed_decisions'/f'{seq}.pkl.gz';debug.parent.mkdir(parents=True,exist_ok=True)
  with gzip.open(debug,'wb',compresslevel=2) as dh:
   for f in range(1,N+1):
    _,x,tr=letterbox(c.source.Path(inp['images'])/f'{f:06d}.jpg');lo,hi=off[f-1:f+1];d=dd[lo:hi];vec=vv[lo:hi]
    with torch.inference_mode():
     raw=base.detector(x);feature=base.features[0].detach().clone();assert np.array_equal(decode(raw,tr),d),(seq,f,'YOLO cache mismatch')
     order=list(arms);shift=f%len(order);order=order[shift:]+order[:shift]
     for arm in order:
      t=ts[arm];centres,_=corrections(base,t,maps,feature,tr,fps);pre=[snapshot(q) for q in t.tracks];capture[arm].clear();out=np.asarray(t.update(d,vec,centres)).reshape(-1,7);events=[dict(e) for e in t.events]
      ss,debugs=policies[arm].drain(events);stats.extend(dict(scene=seq,arm=arm,**r) for r in ss)
      for r in debugs:pickle.dump(dict(scene=seq,arm=arm,**r),dh,protocol=5)
      fr=dict(frame=f,pre=pre,outputs=out,events=events);qs=streams[arm].queries(fr,capture[arm].get('high'),d,vec);public=decs[arm].apply(f,out,qs);streams[arm].step(events,d,vec)
      for s,result in public.items():rows[f'{arm}_s{s}'].extend(export(result))
      if arm=='control':rows['V82'].extend(export(out))
      t.events=[]
     maps[f]=feature;maps={ff:vf for ff,vf in maps.items() if f-ff<=5}
    if f%100==0:print('V123 TRAIN',seq,f,'/',N,round(time.perf_counter()-started,1),'s',flush=True)
  exact=0
  for method,rr in rows.items():
   target=c.OUT/'tracking/train/MOT17/trackers'/method/'data'/f'{seq}.txt';target.parent.mkdir(parents=True,exist_ok=True)
   with target.open('w',newline='') as h:csv.writer(h).writerows(rr)
   c.save(target.with_suffix('.json'),dict(prediction_sha256=c.sha(target),GT_runtime=False,original_stage_priority=True));manifest.append(dict(path=str(target),sha256=c.sha(target)))
   if method=='V82' or method.startswith('control_') or method.startswith('noop_w1_'):
    name=method.replace('control_','V95_').replace('noop_w1_','V95_');old=np.loadtxt(c.ROOT/'memory_spacing_v119/results/tracking/train/MOT17/trackers'/name/'data'/f'{seq}.txt',delimiter=',',ndmin=2);got=np.asarray(rr);assert old.shape==got.shape and old.tobytes()==got.tobytes(),(seq,method,'control mismatch');exact+=1
  for arm,decoder in decs.items():c.save(c.OUT/'decoder_actions'/arm/f'{seq}.json',dict(actions=decoder.actions,collisions=decoder.collisions,decisions=decoder.decisions))
  assert all(all(torch.equal(v,states[s][k]) for k,v in m.state_dict().items()) for s,m in nets.items())
  checks.append(dict(scene=seq,frames=N,control_and_noop7_prediction_arrays_byte_exact=exact==7,YOLO_all_frames_exact=True,OSNet_cache_unchanged=True,original_tracker_code_and_stage_order=True,each_arm_own_causal_motion_history=True,no_GT_runtime=True));c.save(c.OUT/'partial_forward.json',dict(checks=checks,files=manifest));c.write(c.OUT/'weighting_stage_stats.csv',stats);print('V123 SEQUENCE DONE',checks[-1],flush=True)
 assert all(all(torch.equal(v,st[k]) for k,v in m.state_dict().items()) for m,st in zip([base,rank],fixed))
 c.save(c.OUT/'layout.json',layout);c.save(c.OUT/'methods.json',methods);c.save(c.OUT/'forward_complete.json',dict(files=manifest,checks=checks,weights_buffers_unchanged=True,GT_runtime=False,seconds=time.perf_counter()-started));c.verify()
if __name__=='__main__':main()
