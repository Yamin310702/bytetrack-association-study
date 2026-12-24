import bootstrap83 as c
import torch,numpy as np,json,csv,time,collections
from types import SimpleNamespace
from model82 import load
from infer82 import letterbox,decode,encode,corrections
from fusion import load as loadrank,scorer
from tracker import Tracker

def xyah(box):
 b=np.asarray(box,float);w,h=np.maximum(b[2:]-b[:2],1e-6);return np.array([(b[0]+b[2])/2,(b[1]+b[3])/2,w/h,h])
def main():
 p=c.verify();parent=c.b.c.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);ref=c.official();officialkf=ref.loaded['kalman_filter'].KalmanFilter();owner=c.module('v83_offline_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;encoder_module=c.module('v83_encoder',c.ROOT/'neural_recovery_reid/encoder.py');encoder=encoder_module.build();model,_=load(p['checkpoint']);rank,_=loadrank(c.b.verify()['models'][0]['path']);fn=scorer(rank);queries=[];timings=[];checks=[];exclusions=collections.Counter();fixture=False
 for e in parent['full_inputs']:
  seq=e['sequence'];info=e['info'];first=p['boundaries'][seq]+1;last=info['validation_frames'];source=next(r for r in p['inputs'] if r['arm']=='joint_motion' and r['scene']==seq);assert c.sha(source['path'])==source['sha256'];z=np.load(source['path']);gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);gtby={f:gt[gt[:,0]==f] for f in range(1,last+1)};memo={};t=Tracker(info['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');maps={};shadow={};rows=[];fresh=0
  def own(f,box):
   key=(int(f),np.asarray(box,np.float64).tobytes())
   if key not in memo:memo[key]=owner(box,gtby[int(f)])
   return memo[key]
  for f in range(1,last+1):
   a=time.perf_counter_ns();image,x,tr=letterbox(c.Path(e['images'])/f'{f:06d}.jpg');prep=(time.perf_counter_ns()-a)/1e6;lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi];sample=first<=f<first+10
   with torch.inference_mode():
    a=time.perf_counter_ns();raw=model.detector(x);feature=model.features[0].detach().clone();det=decode(raw,tr);cnn=(time.perf_counter_ns()-a)/1e6;assert np.array_equal(det,d),(seq,f,'P3/detection reforward mismatch')
    a=time.perf_counter_ns()
    if sample:vnew=encode(encoder_module,encoder,image,d);assert np.array_equal(vnew,v);fresh+=1
    reid=(time.perf_counter_ns()-a)/1e6 if sample else None
    a=time.perf_counter_ns();centres,aa=corrections(model,t,maps,feature,tr,info['fps']);head=(time.perf_counter_ns()-a)/1e6
   # Shadow official KF sees precisely the observations assigned by live V82.
   predicted={}
   for q in t.tracks:
    if q.id not in shadow:continue
    mean,cov=shadow[q.id];mean=mean.copy()
    if q.state=='lost':mean[7]=0
    predicted[q.id]=officialkf.predict(mean,cov)
   if f>=first:
    for r in aa:
     q=next(q for q in t.tracks if q.id==r['track_id']);exclusions['all_motion_queries']+=1;recent=[own(ff,box) for ff,box,score in q.history[-2:]];gallery=t.gallery[q.id][2] if q.id in t.gallery else None;obs=next((h for h in q.history if h[0]==gallery),None);go=own(gallery,obs[1]) if obs is not None else None
     if len(recent)!=2 or recent[0] is None or recent[0]!=recent[1] or recent[0]!=go:exclusions['uncertain_source']+=1;continue
     gid=recent[0];target=gtby[f];target=target[(target[:,1]==gid)&(target[:,6]!=0)&(target[:,7]==1)]
     if len(target)!=1:exclusions['source_known_current_GT_missing']+=1;continue
     wh=np.maximum(q.box[2:]-q.box[:2],1.);oldctr=(q.box[:2]+q.box[2:])/2;kf=(q.filter.F@q.filter.x)[:2];neural=oldctr+np.array([r['neural_dx_WH'],r['neural_dy_WH']])*wh;blend=centres[q.id];official=predicted[q.id][0][:2];g=target[0];truth=g[2:4]+g[4:6]/2;row=dict(scene=seq,frame=f,gt_id=gid,track_id=q.id,last_seen=q.last_seen,missing_gap=r['gap'],elapsed_frames=f-q.last_seen,elapsed_seconds=(f-q.last_seen)/info['fps'],visibility=float(g[8]),source_w=float(wh[0]),source_h=float(wh[1]),gt_x=float(truth[0]),gt_y=float(truth[1]))
     for name,value in [('own_KF',kf),('official_KF_shadow',official),('neural',neural),('blend',blend)]:
      error=value-truth;row.update({name+'_x':float(value[0]),name+'_y':float(value[1]),name+'_err_x':float(error[0]),name+'_err_y':float(error[1]),name+'_EPE_px':float(np.linalg.norm(error)),name+'_EPE_WH':float(np.linalg.norm(error/wh))})
     queries.append(row);exclusions['paired_clean_queries']+=1
     if not fixture:
      frames=sorted({q.last_seen for q in t.tracks if q.id in centres});pool=[q for q in t.tracks if q.id in centres];bb=np.stack([q.box for q in pool]).astype(np.float32);bb[:,[0,2]]=(bb[:,[0,2]]*tr['sx']+tr['left'])/640;bb[:,[1,3]]=(bb[:,[1,3]]*tr['sy']+tr['top'])/640;torch.save(dict(previous_p3=torch.cat([maps[ff] for ff in frames]),current_p3=feature,boxes=torch.tensor(bb),indices=torch.tensor([frames.index(q.last_seen) for q in pool]),dt=torch.tensor([(f-q.last_seen)/info['fps'] for q in pool],dtype=torch.float32),pixel_box=q.box,scene=seq,frame=f),c.OUT/'benchmark_fixture.pt');fixture=True
   a=time.perf_counter_ns();out=t.update(d,v,centres);tracker=(time.perf_counter_ns()-a)/1e6
   if f>=first:
    rows.extend([[ff-first+1,tid,left,top,right-left,bottom-top,score,-1,-1,-1] for ff,tid,left,top,right,bottom,score in out]);timings.append(dict(scene=seq,frame=f,detections=len(d),motion_queries=len(centres),prep_ms=prep,YOLO_P3_decode_ms=cnn,motion_correction_ms=head,tracker_cached_appearance_ms=tracker,fresh_OSNet_ms=reid,fresh_components_total_ms=prep+cnn+reid+head+tracker if sample else None,scope='sum excludes offline GT/shadowKF/audit; OSNet cached except first10suffix frames'))
   # Commit shadow KF updates using the identical actual detection history.
   alive={q.id for q in t.tracks};shadow={tid:state for tid,state in predicted.items() if tid in alive}
   for q in t.tracks:
    if q.last_seen==f:shadow[q.id]=officialkf.update(*shadow[q.id],xyah(q.box)) if q.id in shadow else officialkf.initiate(xyah(q.box))
   t.events=[];maps[f]=feature;maps={ff:vv for ff,vv in maps.items() if f-ff<=5}
   if f%100==0:print('AUDIT',seq,f,'paired',len(queries),flush=True)
  reference=c.b.OUT/'tracking/validation/MOT17/trackers'/f'joint_motion_s{p["seed"]}'/'data'/f'{seq}.txt';aa=np.asarray(rows);bb=np.loadtxt(reference,delimiter=',',ndmin=2);assert aa.shape==bb.shape and aa.tobytes()==bb.tobytes();checks.append(dict(scene=seq,frames=last,V82_output_exact=True,all_frames_fresh_P3_detection_exact=True,OSNet_fresh_exact_frames=fresh));c.write(c.OUT/'paired_centres.csv',queries);c.write(c.OUT/'timing_trace.csv',timings);c.save(c.OUT/'audit_checks.json',checks);c.save(c.OUT/'query_exclusions.json',dict(exclusions));print('SCENE AUDIT COMPLETE',seq,flush=True)
 assert fixture;c.verify()
if __name__=='__main__':main()
