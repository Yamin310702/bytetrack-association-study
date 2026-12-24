"""GT-free frozen replay; prediction audit is separate from tracking/runtime."""
import common93 as c
import torch,numpy as np,cv2,csv,json,time,gzip,collections,platform
from types import SimpleNamespace
from model82 import load
from infer82 import letterbox,decode,encode,corrections
from fusion import load as loadrank,scorer
from tracker84 import Tracker

def ms():return time.perf_counter_ns()/1e6
def xyah(box):
 b=np.asarray(box,float);w,h=np.maximum(b[2:]-b[:2],1e-6);return np.array([(b[0]+b[2])/2,(b[1]+b[3])/2,w/h,h])
def main():
 p=c.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1);ref=c.official();assert ref.env['byte_revision']==p['official']['revision'];base,_=load(p['checkpoint']);rank,_=loadrank(p['rank_checkpoint']);fn=scorer(rank);enc=c.module('v93_encoder',c.ROOT/'neural_recovery_reid/encoder.py');encoder=enc.build();timings=[];checks=[];layout={};rawpath=c.OUT/'preupdate_predictions.jsonl.gz';c.OUT.mkdir(exist_ok=True);nrecords=0;paired=0;fixture=None
 ST=ref.mod.STrack;orig={k:getattr(ST,k) for k in ['multi_predict','activate','update','re_activate']}
 with gzip.open(rawpath,'wt',compresslevel=1) as log:
  for inp in c.inputs():
   seq=inp['sequence'];N=p['prefix_end'][seq];end=p['train_end'][seq];fps=inp['info']['fps'];spec=next(x for x in p['cache'] if x['scene']==seq);assert c.sha(spec['path'])==spec['sha256']
   with np.load(spec['path']) as z:offsets=z['offsets'][:N+1].copy();n=int(offsets[-1]);boxes=z['boxes'][:n].copy();vectors=z['reid'][:n].copy()
   trackers={m:Tracker(fps,'IoU' if m=='Own_KF_IoU' else 'Learned',None if m=='Own_KF_IoU' else fn,max_low_gap=4,gate_mode='baseline') for m in p['methods'] if m!='Official_ByteTrack'};rows={m:[] for m in p['methods']};fullbase=[];maps={};official_hist={};ctx={};ocounts=[0,0];off=ref.mod.BYTETracker(SimpleNamespace(track_thresh=.6,track_buffer=30,match_thresh=.9,mot20=False),frame_rate=fps);trace=ref.mod.BYTETracker(SimpleNamespace(track_thresh=.6,track_buffer=30,match_thresh=.9,mot20=False),frame_rate=fps);shadow={};okf=ref.loaded['kalman_filter'].KalmanFilter();exact=0;fresh=0
   assert off.max_time_lost==fps and trace.max_time_lost==fps
   def emit(method,tid,history,pred,wh,**extra):
    nonlocal nrecords
    if ctx['frame']<=end:return
    r=dict(scene=seq,frame=ctx['frame'],method=method,track_id=int(tid),observations=[[int(ff),np.asarray(bb).tolist()] for ff,bb in history[-2:]],pred=np.asarray(pred).tolist(),source_wh=np.maximum(np.asarray(wh),1.).tolist(),**extra);log.write(json.dumps(r)+'\n');nrecords+=1
   def multi(pool):
    orig['multi_predict'](pool)
    for q in pool:
     if q.is_activated and q.track_id in official_hist:
      hist=official_hist[q.track_id];bb=hist[-1][1];emit('Official_ByteTrack',q.track_id,hist,q.mean[:2],bb[2:]-bb[:2])
   def append(q,new,frame):
    b=ST.tlwh_to_tlbr(new._tlwh);official_hist.setdefault(q.track_id,[]).append((frame,b.copy()))
   def activate(q,kf,frame):orig['activate'](q,kf,frame);append(q,q,frame)
   def update(q,new,frame):orig['update'](q,new,frame);append(q,new,frame)
   def reactivate(q,new,frame,new_id=False):orig['re_activate'](q,new,frame,new_id);append(q,new,frame)
   def hooks(on):
    ST.multi_predict=staticmethod(multi if on else orig['multi_predict']);ST.activate=activate if on else orig['activate'];ST.update=update if on else orig['update'];ST.re_activate=reactivate if on else orig['re_activate']
   def export(oo):return np.array([[q.track_id,*q.tlwh,q.score] for q in oo],float).reshape(-1,6)
   for f in range(1,N+1):
    ctx['frame']=f;t0=ms();image,x,tr=letterbox(c.a.a.a.b.Path(inp['images'])/f'{f:06d}.jpg');prep=ms()-t0;lo,hi=offsets[f-1:f+1];d=boxes[lo:hi];v=vectors[lo:hi];vzero=np.zeros_like(v)
    with torch.inference_mode():
     t0=ms();raw=base.detector(x);feature=base.features[0].detach().clone();det=decode(raw,tr);cnn=ms()-t0;assert np.array_equal(det,d),(seq,f,'YOLO cache changed')
     reid=None
     if f>end:
      t0=ms();newv=encode(enc,encoder,image,d);reid=ms()-t0;assert np.array_equal(newv,v),(seq,f,'OSNet cache changed');fresh+=1
    # V82 shadow official KF sees exactly V82's committed detection history.
    predicted={}
    for q in trackers['V82'].tracks:
     if q.id in shadow:
      mean,cov=shadow[q.id];mean=mean.copy()
      if q.state=='lost':mean[7]=0
      predicted[q.id]=okf.predict(mean,cov)
    names=list(trackers);shift=f%len(names);names=names[shift:]+names[:shift]
    for name in names:
     t=trackers[name];head=0.;centres={};aa=[]
     if name=='V82':
      with torch.inference_mode():t0=ms();centres,aa=corrections(base,t,maps,feature,tr,fps);head=ms()-t0
     # Snapshot pre-association prediction; no current GT or observation passed here.
     if f>end:
      for q in t.tracks:
       if not q.confirmed or f-q.last_seen-1>t.config.max_missed:continue
       kf=(q.filter.F@q.filter.x)[:2];history=[(ff,bb) for ff,bb,score in q.history[-2:]];wh=q.box[2:]-q.box[:2];extra={}
       if name=='V82' and q.id in centres:
        rr=next(r for r in aa if r['track_id']==q.id);neural=(q.box[:2]+q.box[2:])/2+np.array([rr['neural_dx_WH'],rr['neural_dy_WH']])*wh;extra=dict(own_KF=kf.tolist(),official_KF_shadow=predicted[q.id][0][:2].tolist(),neural=neural.tolist(),motion_applied=True);paired+=1
        if fixture is None:
         pool=[q for q in t.tracks if q.id in centres];frames=sorted({q.last_seen for q in pool});bb=np.stack([q.box for q in pool]).astype(np.float32);bb[:,[0,2]]=(bb[:,[0,2]]*tr['sx']+tr['left'])/640;bb[:,[1,3]]=(bb[:,[1,3]]*tr['sy']+tr['top'])/640;fixture=dict(previous_p3=torch.cat([maps[ff] for ff in frames]),current_p3=feature.clone(),boxes=torch.tensor(bb),indices=torch.tensor([frames.index(q.last_seen) for q in pool]),dt=torch.tensor([(f-q.last_seen)/fps for q in pool],dtype=torch.float32),pixel_box=q.box.copy(),scene=seq,frame=f)
       emit(name,q.id,history,centres.get(q.id,kf),wh,**extra)
     t0=ms();out=t.update(d,vzero if name=='Own_KF_IoU' else v,centres);tracker_ms=ms()-t0
     if name=='V82':
      alive={q.id for q in t.tracks};shadow={tid:st for tid,st in predicted.items() if tid in alive}
      for q in t.tracks:
       if q.last_seen==f:shadow[q.id]=okf.update(*shadow[q.id],xyah(q.box)) if q.id in shadow else okf.initiate(xyah(q.box))
      fullbase.extend([[ff,tid,l,top,r-l,b-top,s,-1,-1,-1] for ff,tid,l,top,r,b,s in out])
     if f>end:
      rows[name].extend([[ff-end,tid,l,top,r-l,b-top,s,-1,-1,-1] for ff,tid,l,top,r,b,s in out]);timings.append(dict(scene=seq,frame=f,method=name,detections=len(d),motion_queries=len(centres),prep_ms=prep,YOLO_P3_decode_ms=cnn,OSNet_ms=reid if name!='Own_KF_IoU' else 0.,motion_ms=head,tracker_ms=tracker_ms,component_sum_ms=prep+cnn+(reid if name!='Own_KF_IoU' else 0.)+head+tracker_ms))
     t.events=[]
    # Time genuine official uninstrumented code, then audit an identical duplicate.
    hooks(False);ref.base.BaseTrack._count=ocounts[0];inpdet=d.copy();t0=ms();o=off.update(inpdet,[tr['h'],tr['w']],[tr['h'],tr['w']]);omt=ms()-t0;ocounts[0]=ref.base.BaseTrack._count;assert np.array_equal(inpdet,d)
    hooks(True);ref.base.BaseTrack._count=ocounts[1]
    try:oo=trace.update(d.copy(),[tr['h'],tr['w']],[tr['h'],tr['w']]);ocounts[1]=ref.base.BaseTrack._count
    finally:hooks(False)
    aa0=export(o);aa1=export(oo);assert aa0.shape==aa1.shape and aa0.tobytes()==aa1.tobytes(),(seq,f,'official observer changed output');exact+=1
    if f>end:
     rows['Official_ByteTrack'].extend([[f-end,*rr,-1,-1,-1] for rr in aa0]);timings.append(dict(scene=seq,frame=f,method='Official_ByteTrack',detections=len(d),motion_queries=0,prep_ms=prep,YOLO_P3_decode_ms=cnn,OSNet_ms=0.,motion_ms=0.,tracker_ms=omt,component_sum_ms=prep+cnn+omt))
    maps[f]=feature;maps={ff:vv for ff,vv in maps.items() if f-ff<=5}
    if f%100==0:print('SAME YOLO4',seq,f,'/',N,'prediction rows',nrecords,flush=True)
   refrows=np.loadtxt(c.a.a.OUT/'reference_prefix'/f'{seq}.csv',delimiter=',',ndmin=2);actual=np.asarray(fullbase);assert refrows.shape==actual.shape and refrows.tobytes()==actual.tobytes(),(seq,'V82 changed')
   for name,rr in rows.items():
    path=c.OUT/'tracking/internal/MOT17/trackers'/name/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as fh:csv.writer(fh).writerows(rr)
    c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),GT_runtime=False,cache_sha256=spec['sha256']))
   layout[seq]=dict(validation_frames=N-end,first_original_frame=end+1);checks.append(dict(scene=seq,prefix_frames=N,measured=N-end,V82_full_prefix_reference_exact=True,official_observer_exact_frames=exact,official_scale=1,official_effective_buffer=fps,all_YOLO_detections_exact=True,OSNet_fresh_exact_frames=fresh,GT_runtime=False));c.save(c.OUT/'replay_checks.json',checks);c.write(c.OUT/'timing_trace.csv',timings)
 c.save(c.OUT/'layout.json',layout);c.save(c.OUT/'methods.json',p['methods']);c.save(c.OUT/'prediction_trace.json',dict(path=str(rawpath),sha256=c.sha(rawpath),records=nrecords,motion_paired_candidates=paired));assert fixture is not None;torch.save(fixture,c.OUT/'benchmark_fixture.pt');c.save(c.OUT/'runtime_environment.json',dict(device='CPU',threads=1,cv2_threads=1,torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),machine=platform.machine(),fresh_OSNet_all_internal_frames=True));c.verify()
if __name__=='__main__':main()
