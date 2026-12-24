import common as c
import torch,numpy as np,cv2,json,csv,argparse
from net import load
from network import load as rank_load,scorer
from tracker import Tracker
from ultralytics.utils.nms import non_max_suppression
def letterbox(path,size=640):
 image=cv2.imread(str(path));assert image is not None
 h,w=image.shape[:2];r=min(size/h,size/w);rw,rh=round(w*r),round(h*r);left,top=(size-rw)//2,(size-rh)//2;canvas=np.full((size,size,3),114,np.uint8);canvas[top:top+rh,left:left+rw]=cv2.resize(image,(rw,rh));tensor=torch.from_numpy(canvas[...,::-1].copy()).permute(2,0,1).float()[None]/255
 return image,tensor,dict(w=w,h=h,sx=rw/w,sy=rh/h,left=left,top=top)
def decode(raw,tr):
 pred=raw[0] if isinstance(raw,(tuple,list)) else raw;det=non_max_suppression(pred.clone(),conf_thres=.1,iou_thres=.7,classes=[0],max_det=1000)[0];b=det[:,:5].cpu().numpy().copy();b[:,[0,2]]=(b[:,[0,2]]-tr['left'])/tr['sx'];b[:,[1,3]]=(b[:,[1,3]]-tr['top'])/tr['sy'];b[:,[0,2]]=np.clip(b[:,[0,2]],0,tr['w']);b[:,[1,3]]=np.clip(b[:,[1,3]],0,tr['h']);return b[(b[:,2:4]>b[:,:2]).all(1)]
def encode(enc,model,image,boxes):
 vec=np.zeros((len(boxes),512),np.float32);valid=[];inputs=[]
 for k,b in enumerate(boxes):
  crop=enc.crop(image,b[:4])
  if crop is not None:valid.append(k);inputs.append(enc.preprocess(crop))
 for start in range(0,len(inputs),64):
  a=model(torch.stack(inputs[start:start+64]));a=torch.nn.functional.normalize(a,dim=1);vec[valid[start:start+64]]=a.cpu().numpy()
 return vec
def main(seed):
 p=c.prepare();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1);enc=c.module('v58_encoder',c.ENCODER/'encoder.py');encoder=enc.build();mi=next(r for r in p['models'] if r['seed']==seed);rank,_=rank_load(mi['path']);fn=scorer(rank);root=c.OUT/'tracking/validation_development_half/MOT17/trackers';audits=[]
 for arm in p['arms']:
  path=c.OUT/'models'/arm/f's{seed}'/'final.pt';assert c.sha(path)==json.loads(path.with_name('summary.json').read_text())['sha256'];m,meta=load(path);before={k:v.clone() for k,v in m.detector.state_dict().items()};method=f'{arm}_s{seed}'
  for e in p['evaluation_inputs']:
   scene=e['sequence'];info=e['info'];t=Tracker(info['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');rows=[];chunks=[];features=[];offsets=[0];parity=None
   with np.load(e['cache']) as zz:reference={k:zz[k] for k in zz.files}
   refvec=np.load(e['features'])['reid'];reuse=False
   for f in range(1,info['validation_frames']+1):
    if arm=='frozen' and f>1 and reuse:
     lo,hi=reference['offsets'][f-1:f+1];boxes=reference['boxes'][lo:hi];v=refvec[lo:hi]
    else:
     original=info['first_original_frame']+f-1;image,x,tr=letterbox(c.Path(e['GT']).parent.parent/'img1'/f'{original:06d}.jpg')
     with torch.inference_mode():boxes=decode(m.detector(x),tr);v=encode(enc,encoder,image,boxes)
     if arm=='frozen' and f==1:
      lo,hi=reference['offsets'][0:2];b=reference['boxes'][lo:hi];rv=refvec[lo:hi];parity=dict(boxes_same_shape=boxes.shape==b.shape,vectors_same_shape=v.shape==rv.shape,boxes_max_abs=float(np.max(np.abs(boxes-b))) if boxes.shape==b.shape and boxes.size else None,vectors_max_abs=float(np.max(np.abs(v-rv))) if v.shape==rv.shape and v.size else None);reuse=boxes.shape==b.shape and v.shape==rv.shape and np.array_equal(boxes,b) and np.array_equal(v,rv)
      if reuse:boxes=b;v=rv
    chunks.append(boxes);features.append(v);offsets.append(offsets[-1]+len(boxes))
    for ff,tid,x,y,x2,y2,score in t.update(boxes,v):rows.append([ff,tid,x,y,x2-x,y2-y,score,-1,-1,-1])
    if f%100==0:print('INFER',seed,arm,scene,f,flush=True)
   target=root/method/'data'/f'{scene}.txt';target.parent.mkdir(parents=True,exist_ok=True)
   with target.open('w',newline='') as h:csv.writer(h).writerows(rows)
   cp=c.OUT/'cache'/method/f'{scene}.npz';cp.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(cp,boxes=np.concatenate(chunks),reid=np.concatenate(features),offsets=np.array(offsets));c.save(target.with_suffix('.json'),dict(prediction_sha256=c.sha(target),model_sha256=c.sha(path),cache_sha256=c.sha(cp),GT_runtime=False));audits.append(dict(seed=seed,arm=arm,scene=scene,frames=info['validation_frames'],frozen_probe=parity,reused_frozen_cache_after_exact_probe=reuse,GT_runtime=False,cache_sha256=c.sha(cp)))
   if arm=='frozen' and reuse:
    ref=c.ROOT/'research_solution_v56/results/tracking/validation_development_half/MOT17/trackers'/f'original_s{seed}'/'data'/f'{scene}.txt';assert np.array_equal(np.array(rows),np.loadtxt(ref,delimiter=',',ndmin=2))
  assert all(torch.equal(v,before[k]) for k,v in m.detector.state_dict().items());c.save(c.OUT/f'inference_s{seed}.json',audits);print('ARM INFERENCE COMPLETE',seed,arm,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
