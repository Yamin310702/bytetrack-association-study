"""Causal online source-memory extension only; raw V82 trajectory unchanged."""
import common125 as c
import json,csv,time,pickle,gzip
import numpy as np,torch,cv2
from model82 import load as loadbase
from infer82 import letterbox,decode,corrections
from fusion import load as loadrank,scorer
from model95 import load
from tracker84 import Tracker
from features96 import Stream as OriginalStream
from stream125 import Stream
from decoder96 import Decoder,snapshot,export
from age125 import Archive,guard,extended_inputs,add_metadata
def main():
 p=c.verify();assert not (c.OUT/'forward_started.json').exists();c.save(c.OUT/'forward_started.json',dict(plan_sha256=c.sha(c.OUT/'plan.json'),GT_runtime=False))
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1)
 base,_=loadbase(p['checkpoint']);rank,_=loadrank(p['rank_checkpoint']);fn=scorer(rank);fixed=[{k:v.clone() for k,v in m.state_dict().items()} for m in [base,rank]]
 arms=['control']+list(p['configs']);methods=['V82']+[f'{a}_s{s}' for a in arms for s in p['seeds']];files=[];checks=[];layout={};logs=[];contexts=[];clock=time.perf_counter()
 for seq in p['scenes']:
  inp=next(x for x in p['inputs'] if x['sequence']==seq);fps=inp['info']['fps'];N=p['train_end'][seq];layout[seq]=dict(validation_frames=N,first_original_frame=1)
  with np.load(next(x['path'] for x in p['cache'] if x['scene']==seq)) as z:off=z['offsets'][:N+1].copy();dd=z['boxes'][:off[-1]].copy();vv=z['reid'][:off[-1]].copy()
  nets={s:load(next(x['path'] for x in p['models'] if x['seed']==s and x['scene']==seq))[0] for s in p['seeds']};states={s:{k:v.clone() for k,v in m.state_dict().items()} for s,m in nets.items()}
  t=Tracker(fps,'Learned',fn,max_low_gap=4,gate_mode='baseline');stock=OriginalStream(fps);streams={seconds:Stream(fps) for seconds in [1.,2.]}
  for seconds,st in streams.items():st.max_source_missed=int(round(seconds*fps))
  decs={a:Decoder(nets,{s:p['biases'][str(s)] for s in p['seeds']}) for a in arms};capture={};archive=Archive(fps,2.);rows={m:[] for m in methods};maps={};geometry_checks=0
  def observe(tt,stage,pool,indices,ov,pred,d,v,reward,allowed):
   if stage=='high':capture['high']=dict(ids=[q.id for q in pool],predictions=np.array([pred[q.id] for q in pool]))
   return reward,allowed
  t.memory_policy=observe
  qpath=c.OUT/'query_diagnostics'/f'{seq}.pkl.gz';qpath.parent.mkdir(parents=True,exist_ok=True)
  with gzip.open(qpath,'wb',compresslevel=2) as qh:
   for f in range(1,N+1):
    _,x,tr=letterbox(c.Path(inp['images'])/f'{f:06d}.jpg');lo,hi=off[f-1:f+1];d=dd[lo:hi];vec=vv[lo:hi]
    with torch.inference_mode():
     raw=base.detector(x);feature=base.features[0].detach().clone();assert np.array_equal(decode(raw,tr),d),(seq,f,'YOLO cache mismatch');centres,_=corrections(base,t,maps,feature,tr,fps);ap,apr=archive.step_before_update(t);pre=[snapshot(q) for q in t.tracks];capture.clear();out=np.asarray(t.update(d,vec,centres)).reshape(-1,7);events=[dict(e) for e in t.events];fr=dict(frame=f,pre=pre,outputs=out,events=events)
     stockqs=stock.queries(fr,capture.get('high'),d,vec);frx,stagex=extended_inputs(fr,capture.get('high'),ap,apr);qs={seconds:add_metadata(st.queries(frx,stagex,d,vec),frx['pre'],f) for seconds,st in streams.items()}
     # Original lifetime must give exactly the same network feature tensors/order.
     assert len(stockqs)==len(qs[1.])
     for a,b in zip(stockqs,qs[1.]):
      assert a['new_ID']==b['new_ID'] and [r['old_ID'] for r in a['candidates']]==[r['old_ID'] for r in b['candidates']]
      assert np.array_equal(a['pair'],b['pair']) and np.array_equal(a['query'],b['query']) and np.array_equal(a['allowed'],b['allowed']),(seq,f,'no-op query changed')
     rows['V82'].extend(export(out));perarm={}
     for arm,decoder in decs.items():
      if arm=='control':inputqs=stockqs
      else:
       cfg=p['configs'][arm];inputqs,ll=guard(qs[cfg['seconds']],fps,cfg['slope']);logs.extend(dict(scene=seq,arm=arm,**r) for r in ll)
      perarm[arm]=inputqs;result=decoder.apply(f,out,inputqs)
      for s,rr in result.items():
       assert np.array_equal(out[:,[0,2,3,4,5,6]],rr[:,[0,2,3,4,5,6]]);rows[f'{arm}_s{s}'].extend(export(rr));geometry_checks+=1
     if stockqs or qs[2.]:
      pickle.dump(dict(frame=f,stock=stockqs,extended=qs[2.],guarded={arm:qq for arm,qq in perarm.items() if arm in p['eligible']}),qh,protocol=5)
      contexts.append(dict(scene=seq,frame=f,queries=len(stockqs),stock_candidates=sum(len(q['candidates']) for q in stockqs),extended_candidates=sum(len(q['candidates']) for q in qs[2.]),extended_eligible=sum(r['allowed'] for q in qs[2.] for r in q['candidates']),older_than_original_TTL=sum(r['gap_frames']>int(fps) and r['allowed'] for q in qs[2.] for r in q['candidates']),archive_IDs=len(archive.tracks)))
     stock.step(events,d,vec)
     for st in streams.values():st.step(events,d,vec)
     t.events=[];maps[f]=feature;maps={ff:vf for ff,vf in maps.items() if f-ff<=5}
    if f%100==0:print('V125 ONLINE TRAIN',seq,f,'/',N,round(time.perf_counter()-clock,1),'s',flush=True)
  exact=0
  for method,rr in rows.items():
   path=c.OUT/'tracking/train/MOT17/trackers'/method/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),GT_runtime=False,online=True,raw_box_set_preserved=True));files.append(dict(path=str(path),sha256=c.sha(path)))
   if method=='V82' or method.startswith('control_') or method.startswith('noop_1s_'):
    name=method.replace('control_','V95_').replace('noop_1s_','V95_');ref=np.loadtxt(c.ROOT/'memory_spacing_v119/results/tracking/train/MOT17/trackers'/name/'data'/f'{seq}.txt',delimiter=',',ndmin=2);new=np.asarray(rr);assert ref.shape==new.shape and ref.tobytes()==new.tobytes(),(seq,method,'control mismatch');exact+=1
  for arm,decoder in decs.items():c.save(c.OUT/'decoder_actions'/arm/f'{seq}.json',dict(actions=decoder.actions,collisions=decoder.collisions,decisions=decoder.decisions))
  assert all(all(torch.equal(v,states[s][k]) for k,v in m.state_dict().items()) for s,m in nets.items())
  checks.append(dict(scene=seq,frames=N,control_noop7_prediction_arrays_byte_exact=exact==7,stock_lifetime_queries_exact=True,geometry_preservation_checks=geometry_checks,YOLO_all_frames_exact=True,OSNet_unchanged=True,raw_tracker_unchanged=True,archive_sources_created=archive.newly_expired));c.save(c.OUT/'partial_forward.json',dict(files=files,checks=checks));c.write(c.OUT/'age_guard_events.csv',logs);c.write(c.OUT/'candidate_contexts.csv',contexts);print('V125 SEQUENCE COMPLETE',checks[-1],flush=True)
 assert all(all(torch.equal(v,st[k]) for k,v in m.state_dict().items()) for m,st in zip([base,rank],fixed))
 c.save(c.OUT/'layout.json',layout);c.save(c.OUT/'methods.json',methods);c.save(c.OUT/'forward_complete.json',dict(files=files,checks=checks,weights_buffers_unchanged=True,GT_runtime=False,seconds=time.perf_counter()-clock));c.verify()
if __name__=='__main__':main()
