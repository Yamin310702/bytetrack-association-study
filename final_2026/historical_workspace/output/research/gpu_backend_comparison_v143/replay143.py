import common143 as c
import numpy as np,torch,cv2,json,csv,time,gzip,configparser,sys,platform
from types import SimpleNamespace
from model82 import load as loadmotion
from infer82 import letterbox,decode,encode,corrections
from fusion import load as loadrank,scorer
from tracker84 import Tracker
from model95 import load as loadbase
from model137 import load as loadperson
from adapter138 import GuardAdapter
from decoder96 import Decoder,snapshot,export
from collect127 import Replica
from stream125 import Stream
from age125 import extended_inputs,add_metadata
from features129 import Context
from gpu143 import DEVICE,sync,encode,corrections,ranker,BaseGPU,FrozenGPU
def ms():return time.perf_counter_ns()/1e6
class SilentGuard(GuardAdapter):
 def forward(self,pair,query):
  q=self.queries[self.position];self.position+=1;score,no=self.base(pair,query);x=torch.tensor(q['context'])[None];s=torch.tensor(q['source'])[None];z=self.frozen.continuity_logit(x,s);person=self.frozen.identity_logit(x);prior=score-4*z.sigmoid();fused=score-4*(z-person.tanh()).sigmoid();return torch.where(prior-no[:,None]-self.bias<=0,torch.minimum(fused,prior),fused),no
def main():
 p=c.verify();assert json.loads((c.OUT/'smoke.json').read_text())['passed'];assert torch.backends.mps.is_available();assert not (c.OUT/'forward_started.json').exists();c.save(c.OUT/'forward_started.json',dict(GT_runtime=False));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1)
 ref=c.module('official141',c.ROOT/'official_replay/run.py');m,_=loadmotion(p['checkpoint']);m.to(DEVICE);rank,_=loadrank(p['rank_checkpoint']);rank.to(DEVICE);enc=c.module('encoder141',c.ROOT/'neural_recovery_reid/encoder.py');encoder=enc.build().to(DEVICE);fn=ranker(rank);nn={'shared':m,'OSNet':encoder,'ranker':rank};initial={name:{k:v.cpu().clone() for k,v in model.state_dict().items()} for name,model in nn.items()};storage={name:dict(parameters=sum(v.numel() for v in model.parameters()),parameter_bytes=sum(v.numel()*v.element_size() for v in model.parameters()),buffer_bytes=sum(v.numel()*v.element_size() for v in model.buffers())) for name,model in nn.items()};storage['detector_only']=dict(parameter_bytes=sum(v.numel()*v.element_size() for v in m.detector.parameters()),buffer_bytes=sum(v.numel()*v.element_size() for v in m.detector.buffers()))
 timings=[];mem=[];files=[];checks=[];numeric=[];ST=ref.mod.STrack;orig={k:getattr(ST,k) for k in ['multi_predict','activate','update','re_activate']};start=time.monotonic()
 with gzip.open(c.OUT/'preupdate_positions.jsonl.gz','wt',compresslevel=1) as log:
  for inp in p['inputs']:
   seq=inp['scene'];N=inp['frames'];fps=inp['fps'];cfg=configparser.ConfigParser();cfg.read(inp['seqinfo']);info=cfg['Sequence'];H=int(info['imHeight']);W=int(info['imWidth'])
   with np.load(inp['cache']) as z:dd=z['boxes'].copy();vv=z['reid'].copy();offsets=z['offsets'].copy()
   t=Tracker(fps,'Learned',fn,max_low_gap=4,gate_mode='baseline');stream=Stream(fps);stream.max_source_missed=int(2*fps);rep=Replica(fps);context=Context(fps);maps={};captured={};history={};framebox={};counts=[0,0];ads={};audits={};dec={}
   for s in p['seeds']:
    base,_=loadbase(next(r['path'] for r in p['models'] if r['seed']==s and r['scene']==seq));person,_=loadperson(next(r['path'] for r in p['trained_models'] if r['seed']==s and r['scene']==seq));base=BaseGPU(base);person=FrozenGPU(person);ads[s]=SilentGuard(base,person,p['biases'][str(s)]);audits[s]=GuardAdapter(base,person,p['biases'][str(s)]);dec[s]=Decoder({s:ads[s]},{s:p['biases'][str(s)]});storage[f'{seq}_s{s}']=dict(parameter_bytes=sum(v.numel()*v.element_size() for model in [base,person] for v in model.parameters()),buffer_bytes=sum(v.numel()*v.element_size() for model in [base,person] for v in model.buffers()))
   rows={name:[] for name in p['methods']};off=ref.mod.BYTETracker(SimpleNamespace(track_thresh=.6,track_buffer=30,match_thresh=.9,mot20=False),frame_rate=fps);trace=ref.mod.BYTETracker(SimpleNamespace(track_thresh=.6,track_buffer=30,match_thresh=.9,mot20=False),frame_rate=fps);guardchecks=0;featurechecks=0
   def observe(tt,stage,pool,indices,ov,pred,d,v,reward,allowed):
    if stage=='high':captured['high']=dict(ids=[q.id for q in pool],predictions=np.array([pred[q.id] for q in pool]))
    return reward,allowed
   t.memory_policy=observe
   def emit(method,tid,obs,pred,wh,motion=False):log.write(json.dumps(dict(method=method,scene=seq,frame=framebox['f'],track_id=int(tid),observations=[[int(ff),np.asarray(b).tolist()] for ff,b in obs[-2:]],pred=np.asarray(pred).tolist(),source_wh=np.maximum(wh,1).tolist(),motion_applied=motion))+'\n')
   def multi(pool):
    orig['multi_predict'](pool)
    for q in pool:
     if q.is_activated and q.track_id in history:
      hh=history[q.track_id];b=hh[-1][1];emit('Official_ByteTrack',q.track_id,hh,q.mean[:2],b[2:]-b[:2])
   def append(q,new,f):history.setdefault(q.track_id,[]).append((f,ST.tlwh_to_tlbr(new._tlwh).copy()));history[q.track_id]=history[q.track_id][-2:]
   def activate(q,kf,f):orig['activate'](q,kf,f);append(q,q,f)
   def update(q,new,f):orig['update'](q,new,f);append(q,new,f)
   def reactivate(q,new,f,new_id=False):orig['re_activate'](q,new,f,new_id);append(q,new,f)
   def hooks(on):
    ST.multi_predict=staticmethod(multi if on else orig['multi_predict']);ST.activate=activate if on else orig['activate'];ST.update=update if on else orig['update'];ST.re_activate=reactivate if on else orig['re_activate']
   def offout(oo):return np.array([[q.track_id,*q.tlwh,q.score] for q in oo],float).reshape(-1,6)
   for f in range(1,N+1):
    framebox['f']=f;lo,hi=offsets[f-1:f+1];d=dd[lo:hi];v=vv[lo:hi];now=ms();image,x,tr=letterbox(c.Path(inp['images'])/f'{f:06d}.jpg');prep=ms()-now
    with torch.inference_mode():
     sync();now=ms();raw=m.detector(x.to(DEVICE));feature=m.features[0].detach().clone();pred=raw[0] if isinstance(raw,(tuple,list)) else raw;fresh=decode(pred.cpu(),tr);sync();cnn=ms()-now;numeric.append(dict(scene=seq,frame=f,module='YOLO',cached_count=len(d),GPU_count=len(fresh),exact=bool(np.array_equal(fresh,d)),max_rowwise_abs_difference=float(np.max(np.abs(fresh-d))) if len(fresh)==len(d) and len(d) else None))
     osnet=float('nan')
     if f==1 or f%50==0 or f==N:
      sync();now=ms();fv=encode(enc,encoder,image,d);sync();osnet=ms()-now;numeric.append(dict(scene=seq,frame=f,module='OSNet',cached_count=len(v),GPU_count=len(fv),exact=bool(np.array_equal(fv,v)),max_rowwise_abs_difference=float(np.max(np.abs(fv-v))) if len(v) else 0.))
     def official_step():
      hooks(False);ref.base.BaseTrack._count=counts[0];now=ms();oo=off.update(d.copy(),[H,W],[H,W]);dt=ms()-now;counts[0]=ref.base.BaseTrack._count;return offout(oo),dt
     def own_step():
      nonlocal guardchecks,featurechecks
      sync();now=ms();centres,_=corrections(m,t,maps,feature,tr,fps);sync();motion_ms=ms()-now
      for q in t.tracks:
       if q.confirmed and f-q.last_seen-1<=t.config.max_missed:emit('V138_geometry',q.id,[(ff,b) for ff,b,ss in q.history[-2:]],centres.get(q.id,(q.filter.F@q.filter.x)[:2]),q.box[2:]-q.box[:2],q.id in centres)
      now=ms();pre=[snapshot(q) for q in t.tracks];pre_ms=ms()-now;captured.clear();sync();now=ms();out=np.asarray(t.update(d,v,centres)).reshape(-1,7);sync();tracker_ms=ms()-now;events=[dict(e) for e in t.events];fr=dict(frame=f,pre=pre,outputs=out,events=events)
      now=ms();ap,apr=rep.before(f,fr,captured.get('high'));fx,hx=extended_inputs(fr,captured.get('high'),ap,apr);qs=add_metadata(stream.queries(fx,hx,d,v),fx['pre'],f);qs=context.queries(qs,d,v,f);query_ms=ms()-now
      results={};dt={};order=p['seeds'][f%3:]+p['seeds'][:f%3]
      for s in order:
       ads[s].bind(qs);sync();now=ms();results[s]=dec[s].apply(f,out,qs)[s];sync();dt[s]=ms()-now
       audits[s].bind(qs)
       for q in qs:
        a=torch.tensor(q['pair'])[None];b=torch.tensor(q['query'])[None];zz=ads[s].position;ads[s].position=audits[s].position;got=ads[s](a,b);ads[s].position=zz;refscore=audits[s](a,b);assert all(torch.equal(vv,ww) for vv,ww in zip(got,refscore));guardchecks+=1
       audits[s].events=[]
       dec[s].actions=[];dec[s].decisions=[];dec[s].collisions=[]
      now=ms();stream.step(events,d,v);context.step(events,d,v);rep.after(f,events,d);stream_ms=ms()-now;t.events=[]
      return out,motion_ms,tracker_ms,pre_ms+query_ms+stream_ms,results,dt,len(centres),len(qs),sum(len(q['candidates']) for q in qs)
     if f%2:oo,off_ms=official_step();out,motion,tracking,extra,results,dt,nmotion,nq,npairs=own_step()
     else:out,motion,tracking,extra,results,dt,nmotion,nq,npairs=own_step();oo,off_ms=official_step()
     hooks(True);ref.base.BaseTrack._count=counts[1]
     try:traced=trace.update(d.copy(),[H,W],[H,W]);counts[1]=ref.base.BaseTrack._count
     finally:hooks(False)
     assert np.array_equal(offout(traced),oo),(seq,f,'observer')
    rows['Official_ByteTrack'].extend([[f,*rr,-1,-1,-1] for rr in oo])
    for s,rr in results.items():rows[f'V138_s{s}'].extend(export(rr))
    for method in p['methods']:
     own=method.startswith('V138');rel=extra+dt[int(method.split('_s')[-1])] if own else 0.;assoc=motion+tracking+rel if own else off_ms;timings.append(dict(scene=seq,frame=f,method=method,in_summary=f>10,prep_ms=prep,YOLO_ms=cnn,OSNet_ms=osnet if own else 0.,motion_ms=motion if own else 0.,rawtracker_ms=tracking if own else off_ms,context_relink_ms=rel,tracking_only_ms=assoc,pipeline_component_sum_ms=prep+cnn+(osnet if own else 0.)+assoc))
    maps[f]=feature;maps={ff:z for ff,z in maps.items() if f-ff<=5}
    if f==1 or f%100==0 or f==N:sync();mem.append(dict(scene=seq,frame=f,processwide_allocated_bytes=torch.mps.current_allocated_memory(),processwide_driver_bytes=torch.mps.driver_allocated_memory(),not_per_tracker_or_peak=True))
    if f%100==0:print('LIVE',seq,f,'/',N,'elapsed_s',round(time.monotonic()-start),flush=True)
   for method,rr in rows.items():
    path=c.OUT/'tracking/full_train/MOT17/trackers'/method/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
    if method=='Official_ByteTrack':
     old=c.parent.OUT/'tracking/full_train/MOT17/trackers'/method/'data'/f'{seq}.txt';assert np.array_equal(np.array(rr),np.loadtxt(old,delimiter=',',ndmin=2)),(seq,method,'archive')
    files.append(dict(path=str(path),sha256=c.sha(path)));c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),GT_runtime=False))
   checks.append(dict(scene=seq,frames=N,fresh_GPU_YOLO_forwards=N,fresh_GPU_OSNet_samples=len(set([1,N]+list(range(50,N+1,50)))),official_observer_exact=N,official_CPU_array_exact=True,fixed_boxes_and_descriptors=True,guard_equation_checks=guardchecks));c.write(c.OUT/'timing_trace.csv',timings);c.write(c.OUT/'GPU_memory_samples.csv',mem);c.write(c.OUT/'backend_numeric_differences.csv',numeric);c.save(c.OUT/'partial_forward.json',checks);print('SCENE EXACT',seq,flush=True)
 assert all(all(torch.equal(v.cpu(),initial[n][k]) for k,v in model.state_dict().items()) for n,model in nn.items());c.save(c.OUT/'model_storage.json',storage);c.save(c.OUT/'forward_complete.json',dict(checks=checks,files=files,all_weights_buffers_unchanged=True,position_log_sha256=c.sha(c.OUT/'preupdate_positions.jsonl.gz'),seconds=time.monotonic()-start));c.save(c.OUT/'runtime_environment.json',dict(platform=platform.platform(),machine=platform.machine(),python=sys.version,torch=torch.__version__,numpy=np.__version__,opencv=cv2.__version__,device='Apple MPS + CPU hybrid',torch_threads=1,MPS_available=torch.backends.mps.is_available(),MPS_fallback_disabled=True,synchronize_timing=True));c.save(c.OUT/'methods.json',p['methods']);c.save(c.OUT/'layout.json',dict(full_train={x['scene']:dict(validation_frames=x['frames']) for x in p['inputs']}));c.verify()
if __name__=='__main__':main()
