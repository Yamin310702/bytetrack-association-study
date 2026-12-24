import bootstrap82 as b
import torch,numpy as np,cv2,csv,json
from model82 import load
from fusion import load as loadrank,scorer
from tracker import Tracker
from ultralytics.utils.nms import non_max_suppression

def letterbox(path):
 image=cv2.imread(str(path));assert image is not None;h,w=image.shape[:2];size=640;r=min(size/h,size/w);rw,rh=round(w*r),round(h*r);left,top=(size-rw)//2,(size-rh)//2;canvas=np.full((size,size,3),114,np.uint8);canvas[top:top+rh,left:left+rw]=cv2.resize(image,(rw,rh));x=torch.from_numpy(canvas[...,::-1].copy()).permute(2,0,1).float()[None]/255;return image,x,dict(w=w,h=h,sx=rw/w,sy=rh/h,left=left,top=top,size=size)
def decode(raw,tr):
 pred=raw[0] if isinstance(raw,(list,tuple)) else raw;d=non_max_suppression(pred.clone(),conf_thres=.1,iou_thres=.7,classes=[0],max_det=1000)[0];a=d[:,:5].cpu().numpy().copy();a[:,[0,2]]=(a[:,[0,2]]-tr['left'])/tr['sx'];a[:,[1,3]]=(a[:,[1,3]]-tr['top'])/tr['sy'];a[:,[0,2]]=np.clip(a[:,[0,2]],0,tr['w']);a[:,[1,3]]=np.clip(a[:,[1,3]],0,tr['h']);return a[(a[:,2:4]>a[:,:2]).all(1)]
def encode(enc,model,image,boxes):
 vec=np.zeros((len(boxes),512),np.float32);valid=[];inputs=[]
 for k,a in enumerate(boxes):
  crop=enc.crop(image,a[:4])
  if crop is not None:valid.append(k);inputs.append(enc.preprocess(crop))
 for st in range(0,len(inputs),64):vec[valid[st:st+64]]=torch.nn.functional.normalize(model(torch.stack(inputs[st:st+64])),dim=1).cpu().numpy()
 return vec

def corrections(m,t,maps,current,tr,fps,alpha=.25):
 if alpha==0:return {},[]
 f=t.frame+1;tracks=[q for q in t.tracks if q.confirmed and q.state=='lost' and 1<=f-q.last_seen-1<=4 and q.last_seen in maps]
 if not tracks:return {},[]
 frames=sorted({q.last_seen for q in tracks});assert all(ff<f for ff in frames);past=torch.cat([maps[ff] for ff in frames]);ix=torch.tensor([frames.index(q.last_seen) for q in tracks]);boxes=np.stack([q.box for q in tracks]).astype(np.float32);norm=boxes.copy();norm[:,[0,2]]=(norm[:,[0,2]]*tr['sx']+tr['left'])/640;norm[:,[1,3]]=(norm[:,[1,3]]*tr['sy']+tr['top'])/640;dt=torch.tensor([(f-q.last_seen)/fps for q in tracks],dtype=torch.float32);delta=m.motion_from_p3(past,current,torch.tensor(norm),dt,ix).numpy();centres={};audit=[]
 for q,dis,box in zip(tracks,delta,boxes):
  neural=(box[:2]+box[2:])/2+dis*(box[2:]-box[:2]);kf=(q.filter.F@q.filter.x)[:2];target=(1-alpha)*kf+alpha*neural;centres[q.id]=target;audit.append(dict(frame=f,track_id=q.id,gap=f-q.last_seen-1,last_seen=q.last_seen,neural_dx_WH=float(dis[0]),neural_dy_WH=float(dis[1]),KF_to_corrected_pixels=float(np.linalg.norm(target-kf))))
 return centres,audit

def main():
 p=b.verify();parent=b.c.verify();seed=p['seed'];torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1);enc=b.module('v82_encoder',b.ROOT/'neural_recovery_reid/encoder.py');encoder=enc.build();base,_=loadrank(p['models'][0]['path']);fn=scorer(base);checks=[];methods=[];layout={};audit=[]
 for arm in p['arms']:
  path=b.OUT/'models'/arm/'final.pt';m,_=load(path);initial={k:v.clone() for k,v in m.state_dict().items()};names=['V71','frozen_motion'] if arm=='frozen_motion' else ['joint_detector','joint_motion']
  for e in parent['full_inputs']:
   seq=e['sequence'];info=e['info'];first=p['train_boundaries'][seq]+1;last=info['validation_frames'];layout[seq]=dict(validation_frames=last-first+1,first_original_frame=first);ce=next(x for x in p['cached_inputs'] if x['sequence']==seq);assert b.sha(ce['path'])==ce['sha256']
   with np.load(ce['path']) as z:cache={k:z[k] for k in z.files}
   ts={name:Tracker(info['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline') for name in names};rows={name:[] for name in names};maps={};chunks=[];vectors=[];offsets=[0];probes=0;boxexact=True
   for f in range(1,last+1):
    image,x,tr=letterbox(b.Path(e['images'])/f'{f:06d}.jpg')
    with torch.inference_mode():
     raw=m.detector(x);feature=m.features[0].detach().clone();d=decode(raw,tr)
     if arm=='frozen_motion':
      lo,hi=cache['offsets'][f-1:f+1];ref=cache['boxes'][lo:hi];rv=cache['reid'][lo:hi];assert np.array_equal(d,ref),(seq,f,'E4 detections differ');v=rv
      if f in [1,first,last]:fresh=encode(enc,encoder,image,d);assert np.array_equal(fresh,rv),(seq,f,'frozen OSNet mismatch');probes+=1
     else:v=encode(enc,encoder,image,d)
     for name,t in ts.items():
      centres,aa=corrections(m,t,maps,feature,tr,info['fps']) if name in ['frozen_motion','joint_motion'] else ({},[])
      audit.extend(dict(sequence=seq,arm=name,measured=f>=first,**r) for r in aa)
      assert corrections(m,t,maps,feature,tr,info['fps'],0)==({},[])
      for ff,tid,left,top,right,bottom,score in t.update(d,v,centres):
       if f>=first:rows[name].append([ff-first+1,tid,left,top,right-left,bottom-top,score,-1,-1,-1])
      t.events=[]
     maps[f]=feature;maps={ff:vv for ff,vv in maps.items() if f-ff<=5}
    chunks.append(d);vectors.append(v);offsets.append(offsets[-1]+len(d))
    if f%100==0:print('INFER',arm,seq,f,flush=True)
   cp=b.OUT/'cache'/arm/f'{seq}.npz';cp.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(cp,boxes=np.concatenate(chunks),reid=np.concatenate(vectors),offsets=np.array(offsets));exact=None
   if arm=='frozen_motion':
    ref=b.ROOT/'learned_safe_recovery_v73/results/label_tracking/selection/MOT17/trackers'/f'baseline_s{seed}'/'data'/f'{seq}.txt';aa=np.asarray(rows['V71']);bb=np.loadtxt(ref,delimiter=',',ndmin=2);exact=aa.shape==bb.shape and aa.tobytes()==bb.tobytes();assert exact
   for name in names:
    method=f'{name}_s{seed}';target=b.OUT/'tracking/validation/MOT17/trackers'/method/'data'/f'{seq}.txt';target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('w',newline='') as h:csv.writer(h).writerows(rows[name])
    b.save(target.with_suffix('.json'),dict(prediction_sha256=b.sha(target),checkpoint_sha256=b.sha(path),cache_sha256=b.sha(cp),GT_runtime=False,motion_active=name in ['joint_motion','frozen_motion']));methods.append(method)
   checks.append(dict(arm=arm,sequence=seq,frames=last,measured_frames=last-first+1,baseline_archive_exact=exact,E4_all_frame_detection_exact=arm=='frozen_motion',OSNet_fresh_exact_probes=probes,same_detections_and_vectors_within_arm=True,GT_runtime=False));b.save(b.OUT/'partial_inference_checks.json',checks);print('SCENE DONE',checks[-1],flush=True)
  assert all(torch.equal(v,initial[k]) for k,v in m.state_dict().items())
 b.save(b.OUT/'inference_checks.json',checks);b.save(b.OUT/'layout.json',layout);b.save(b.OUT/'methods.json',list(dict.fromkeys(methods)));b.write(b.OUT/'motion_corrections.csv',audit);b.verify()
if __name__=='__main__':main()
