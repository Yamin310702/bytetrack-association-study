"""Frozen GT-free replay and measured component/state costs. GT audit separate."""
import common113 as c
import numpy as np,torch,cv2,json,csv,time,gzip,configparser,sys,types,platform
from types import SimpleNamespace
from model82 import load as loadbase
from infer82 import letterbox,decode,encode,corrections
from fusion import load as loadrank,scorer
from tracker84 import Tracker
from model95 import load as loadrelink
sys.path.insert(0,str(c.ROOT/'frozen_validation_v96'))
from features96 import Stream
from decoder96 import Decoder,snapshot,export

def ms():return time.perf_counter_ns()/1e6

def retained_bytes(root):
 seen=set();stores=set()
 def walk(x):
  if id(x) in seen:return 0
  seen.add(id(x))
  if isinstance(x,np.ndarray):
   n=sys.getsizeof(x)
   if x.base is not None:n+=walk(x.base)
   return n
  if isinstance(x,torch.Tensor):
   st=x.untyped_storage();key=(st.data_ptr(),st.nbytes());n=sys.getsizeof(x)
   if key not in stores:stores.add(key);n+=st.nbytes()
   return n
  if x is None or isinstance(x,(str,bytes,int,float,bool,np.generic)):return sys.getsizeof(x)
  if isinstance(x,(types.ModuleType,types.FunctionType,type)):return 0
  n=sys.getsizeof(x)
  if isinstance(x,dict):return n+sum(walk(k)+walk(v) for k,v in x.items())
  if isinstance(x,(list,tuple,set)):return n+sum(walk(v) for v in x)
  if hasattr(x,'__dict__'):return n+walk(x.__dict__)
  return n
 return walk(root)

def main():
 p=c.verify();assert not (c.OUT/'forward_started.json').exists();c.save(c.OUT/'forward_started.json',dict(plan_sha256=c.sha(c.OUT/'plan.json'),GT_runtime=False));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1)
 ref=c.module('v113_official',c.ROOT/'official_replay/run.py');base,_=loadbase(p['checkpoint']);rank,_=loadrank(p['rank_checkpoint']);fn=scorer(rank);enc=c.module('v113_encoder',c.ROOT/'neural_recovery_reid/encoder.py');encoder=enc.build();models={r['seed']:loadrelink(r['path'])[0] for r in p['models']};biases={r['seed']:r['bias'] for r in p['models']};nnmodels={'YOLO_motion_shared':base,'OSNet':encoder,'identity_ranker':rank,**{f'V95_s{s}':m for s,m in models.items()}};initial={n:{k:v.clone() for k,v in m.state_dict().items()} for n,m in nnmodels.items()};c.save(c.OUT/'model_storage.json',{n:dict(parameters=sum(x.numel() for x in m.parameters()),parameter_bytes=sum(x.numel()*x.element_size() for x in m.parameters()),buffer_bytes=sum(x.numel()*x.element_size() for x in m.buffers())) for n,m in nnmodels.items()})
 timings=[];mem=[];checks=[];files=[];ST=ref.mod.STrack;orig={k:getattr(ST,k) for k in ['multi_predict','activate','update','re_activate']};start=time.monotonic();position=c.OUT/'preupdate_positions.jsonl.gz'
 with gzip.open(position,'wt',compresslevel=1) as log:
  for seq in p['scenes']:
   root=c.Path(p['data_root'])/'train'/seq;cfg=configparser.ConfigParser();cfg.read(root/'seqinfo.ini');info=cfg['Sequence'];N=int(info['seqLength']);fps=float(info['frameRate']);H=int(info['imHeight']);W=int(info['imWidth']);spec=next(r for r in p['same_detection_cache'] if r['sequence']==seq)
   with np.load(spec['path']) as z:boxes=z['boxes'].copy();vectors=z['reid'].copy();offsets=z['offsets'].copy()
   t=Tracker(fps,'Learned',fn,max_low_gap=4,gate_mode='baseline');stream=Stream(fps);dec={s:Decoder({s:m},{s:biases[s]}) for s,m in models.items()};maps={};captured={};rows={name:[] for name in ['V82','Official_ByteTrack']+[f'V95_s{s}' for s in models]};hist={};ctx={};counts=[0,0];off=ref.mod.BYTETracker(SimpleNamespace(track_thresh=.6,track_buffer=30,match_thresh=.9,mot20=False),frame_rate=fps);trace=ref.mod.BYTETracker(SimpleNamespace(track_thresh=.6,track_buffer=30,match_thresh=.9,mot20=False),frame_rate=fps)
   def observe(tt,stage,pool,indices,ov,pred,d,v,reward,allowed):
    if stage=='high':captured['high']=dict(ids=[q.id for q in pool],predictions=np.array([pred[q.id] for q in pool]))
    return reward,allowed
   t.memory_policy=observe
   def emit(method,tid,obs,pred,wh,motion=False):log.write(json.dumps(dict(method=method,scene=seq,frame=ctx['f'],track_id=int(tid),observations=[[int(ff),np.asarray(bb).tolist()] for ff,bb in obs[-2:]],pred=np.asarray(pred).tolist(),source_wh=np.maximum(wh,1.).tolist(),motion_applied=motion))+'\n')
   def multi(pool):
    orig['multi_predict'](pool)
    for q in pool:
     if q.is_activated and q.track_id in hist:
      hh=hist[q.track_id];b=hh[-1][1];emit('Official_ByteTrack',q.track_id,hh,q.mean[:2],b[2:]-b[:2])
   def append(q,new,frame):hist.setdefault(q.track_id,[]).append((frame,ST.tlwh_to_tlbr(new._tlwh).copy()));hist[q.track_id]=hist[q.track_id][-2:]
   def activate(q,kf,f):orig['activate'](q,kf,f);append(q,q,f)
   def update(q,new,f):orig['update'](q,new,f);append(q,new,f)
   def reactivate(q,new,f,new_id=False):orig['re_activate'](q,new,f,new_id);append(q,new,f)
   def hooks(on):
    ST.multi_predict=staticmethod(multi if on else orig['multi_predict']);ST.activate=activate if on else orig['activate'];ST.update=update if on else orig['update'];ST.re_activate=reactivate if on else orig['re_activate']
   def offout(oo):return np.array([[q.track_id,*q.tlwh,q.score] for q in oo],float).reshape(-1,6)
   for f in range(1,N+1):
    ctx['f']=f;now=ms();image,x,tr=letterbox(root/'img1'/f'{f:08d}.jpg');prep=ms()-now;lo,hi=offsets[f-1:f+1];d=boxes[lo:hi];v=vectors[lo:hi]
    with torch.inference_mode():
     now=ms();raw=base.detector(x);feature=base.features[0].detach().clone();freshd=decode(raw,tr);cnn=ms()-now;assert freshd.dtype==d.dtype and freshd.tobytes()==d.tobytes(),(seq,f,'YOLO')
     now=ms();freshv=encode(enc,encoder,image,d);osnet=ms()-now;assert freshv.shape==v.shape and freshv.tobytes()==v.tobytes(),(seq,f,'OSNet')
     def official_step():
      hooks(False);ref.base.BaseTrack._count=counts[0];inp=d.copy();now=ms();oo=off.update(inp,[H,W],[H,W]);dt=ms()-now;counts[0]=ref.base.BaseTrack._count;assert inp.tobytes()==d.tobytes();return offout(oo),dt
     def own_step():
      now=ms();centres,aa=corrections(base,t,maps,feature,tr,fps);motion=ms()-now
      for q in t.tracks:
       if q.confirmed and f-q.last_seen-1<=t.config.max_missed:
        emit('V82',q.id,[(ff,bb) for ff,bb,ss in q.history[-2:]],centres.get(q.id,(q.filter.F@q.filter.x)[:2]),q.box[2:]-q.box[:2],q.id in centres)
      now=ms();pre=[snapshot(q) for q in t.tracks];snapshot_ms=ms()-now;captured.clear();now=ms();out=np.asarray(t.update(d,v,centres)).reshape(-1,7);tracking=ms()-now;events=[dict(e) for e in t.events];live=dict(frame=f,pre=pre,outputs=out,events=events)
      now=ms();queries=stream.queries(live,captured.get('high'),d,v);query_ms=ms()-now;results={};dectimes={}
      order=list(models);shift=f%len(order);order=order[shift:]+order[:shift]
      for s in order:
       now=ms();results[s]=dec[s].apply(f,out,queries)[s];dectimes[s]=ms()-now
      now=ms();stream.step(events,d,v);stream_ms=ms()-now;t.events=[]
      return out,motion,tracking,snapshot_ms+query_ms+stream_ms,results,dectimes,len(centres),len(queries),sum(len(q['candidates']) for q in queries)
     if f%2:oo,official_ms=official_step();out,motion,tracking,extra,results,dectimes,nmotion,nqueries,npairs=own_step()
     else:out,motion,tracking,extra,results,dectimes,nmotion,nqueries,npairs=own_step();oo,official_ms=official_step()
     hooks(True);ref.base.BaseTrack._count=counts[1]
     try:traced=trace.update(d.copy(),[H,W],[H,W]);counts[1]=ref.base.BaseTrack._count
     finally:hooks(False)
     trr=offout(traced);assert oo.shape==trr.shape and oo.tobytes()==trr.tobytes(),(seq,f,'observer')
    rows['V82'].extend(export(out));rows['Official_ByteTrack'].extend([[f,*rr,-1,-1,-1] for rr in oo])
    for s,rr in results.items():rows[f'V95_s{s}'].extend(export(rr))
    for method in rows:
     own=method!='Official_ByteTrack';rel=extra+dectimes[int(method.split('s')[-1])] if method.startswith('V95_s') else 0.;timings.append(dict(scene=seq,frame=f,method=method,in_summary=f>10,detections=len(d),tracks=len(t.tracks) if own else len(off.tracked_stracks)+len(off.lost_stracks),motion_queries=nmotion if own else 0,relink_queries=nqueries if method.startswith('V95') else 0,relink_pairs=npairs if method.startswith('V95') else 0,prep_ms=prep,YOLO_ms=cnn,OSNet_ms=osnet if own else 0.,motion_ms=motion if own else 0.,tracker_ms=tracking if own else official_ms,relink_ms=rel,association_components_ms=(tracking+motion+rel if own else official_ms),pipeline_component_sum_ms=prep+cnn+(osnet+motion+tracking+rel if own else official_ms)))
    maps[f]=feature;maps={ff:vv for ff,vv in maps.items() if f-ff<=5}
    if f==1 or f%100==0 or f==N:
     core={'tracks':t.tracks,'gallery':t.gallery,'maps':maps,'config':t.config,'next_id':t.next_id,'frame':t.frame};ob={'tracked':off.tracked_stracks,'lost':off.lost_stracks,'removed':off.removed_stracks,'KF':off.kalman_filter,'frame':off.frame_id};bmem=retained_bytes(core);mem.append(dict(scene=seq,frame=f,method='V82',retained_bytes=bmem,tracks=len(t.tracks),history_records=sum(len(q.history) for q in t.tracks),gallery_IDs=len(t.gallery),aliases=0));mem.append(dict(scene=seq,frame=f,method='Official_ByteTrack',retained_bytes=retained_bytes(ob),tracks=len(off.tracked_stracks)+len(off.lost_stracks),history_records=0,gallery_IDs=0,aliases=0))
     for s in models:mem.append(dict(scene=seq,frame=f,method=f'V95_s{s}',retained_bytes=retained_bytes({'V82':core,'stream':stream,'aliases':dec[s].aliases}),tracks=len(t.tracks),history_records=sum(len(q.history) for q in t.tracks)+sum(len(h) for h in stream.hist.values()),gallery_IDs=len(stream.gallery),aliases=len(dec[s].aliases[s])))
    if f%100==0:print('V113 SAME INPUT',seq,f,'/',N,flush=True)
   for method,rr in rows.items():
    path=c.OUT/'predictions'/method/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
    archived=c.parent.OUT/'tracking/external/MOT17/trackers'/method/'data'/f'{seq}.txt';got=np.asarray(rr);expected=np.loadtxt(archived,delimiter=',',ndmin=2);assert got.shape==expected.shape and got.tobytes()==expected.tobytes(),(seq,method,'archive');files.append(dict(path=str(path),sha256=c.sha(path),method=method,scene=seq,archive_array_exact=True))
   checks.append(dict(scene=seq,frames=N,fresh_YOLO_exact=N,fresh_OSNet_exact=N,official_observer_exact=N,all5_prediction_arrays_archive_exact=True));c.save(c.OUT/'partial_forward.json',checks);c.write(c.OUT/'timing_trace.csv',timings);c.write(c.OUT/'state_memory_trace.csv',mem);print('SCENE EXACT',seq,N,flush=True)
 assert all(all(torch.equal(v,initial[n][k]) for k,v in m.state_dict().items()) for n,m in nnmodels.items());c.save(c.OUT/'forward_complete.json',dict(checks=checks,files=files,all_weights_buffers_unchanged=True,GT_runtime=False,seconds=time.monotonic()-start,position_log_sha256=c.sha(position)));c.save(c.OUT/'runtime_environment.json',dict(platform=platform.platform(),machine=platform.machine(),python=sys.version,torch=torch.__version__,numpy=np.__version__,opencv=cv2.__version__,torch_threads=1,device='CPU',timing_warmup_frames_per_scene=10));c.verify();print('V113 ALL EXACT; FORWARD LOCKED',flush=True)
if __name__=='__main__':main()
