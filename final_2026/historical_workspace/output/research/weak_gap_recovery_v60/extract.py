import common as c
import torch,numpy as np,json,argparse
from net import load
io=c.module('v60_original_io',c.V58/'infer.py')
from ultralytics.utils.nms import non_max_suppression
def decode(raw,tr):
 pred=raw[0] if isinstance(raw,(tuple,list)) else raw;b=non_max_suppression(pred.clone(),conf_thres=.08,iou_thres=.7,classes=[0],max_det=1000)[0][:,:5].cpu().numpy().copy();b[:,[0,2]]=(b[:,[0,2]]-tr['left'])/tr['sx'];b[:,[1,3]]=(b[:,[1,3]]-tr['top'])/tr['sy'];b[:,[0,2]]=np.clip(b[:,[0,2]],0,tr['w']);b[:,[1,3]]=np.clip(b[:,[1,3]],0,tr['h']);return b[(b[:,2:4]>b[:,:2]).all(1)]
def main(seed):
 p=c.prepare();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);io.cv2.setNumThreads(1);mi=next(r for r in p['detector_models'] if r['seed']==seed);m,_=load(mi['path']);before={k:v.clone() for k,v in m.detector.state_dict().items()};enc=c.module('v60_encoder',c.ENCODER/'encoder.py');encoder=enc.build();audits=[]
 for e in [r for r in p['inputs'] if r['seed']==seed]:
  with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
  scene=e['sequence'];info=e['info'];chunks=[];vecs=[];offsets=[0];weak_total=0
  for f in range(1,info['validation_frames']+1):
   lo,hi=z['offsets'][f-1:f+1];strong=z['boxes'][lo:hi];v=z['reid'][lo:hi];original=info['first_original_frame']+f-1;image,x,tr=io.letterbox(c.Path(e['GT']).parent.parent/'img1'/f'{original:06d}.jpg')
   with torch.inference_mode():
    low=decode(m.detector(x),tr);b=low[low[:,4]>=.10];assert np.array_equal(b,strong),f'Normal detections changed at{scene}:{f}';weak=low[low[:,4]<.10];assert not len(weak) or ((weak[:,4]>=.08)&(weak[:,4]<.10)).all();wv=io.encode(enc,encoder,image,weak)
   allb=np.concatenate([strong,weak]);allv=np.concatenate([v,wv]);chunks.append(allb);vecs.append(allv);offsets.append(offsets[-1]+len(allb));weak_total+=len(weak)
   if f%100==0:print('EXTRACT',seed,scene,f,'weak boxes',weak_total,flush=True)
  cp=c.OUT/'cache'/f's{seed}'/f'{scene}.npz';cp.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(cp,boxes=np.concatenate(chunks),reid=np.concatenate(vecs),offsets=np.array(offsets));r=dict(seed=seed,sequence=scene,frames=info['validation_frames'],weak_boxes=weak_total,strong_boxes=len(z['boxes']),all_normal_boxes_exact=True,all_strong_features_reused_exact=True,model_sha256=c.sha(mi['path']),cache_sha256=c.sha(cp));c.save(cp.with_suffix('.json'),r);audits.append(r);print('EXTRACTION COMPLETE',r,flush=True)
 assert all(torch.equal(v,before[k]) for k,v in m.detector.state_dict().items());c.save(c.OUT/f'extraction_s{seed}.json',dict(sequences=audits,weights_unchanged=True,GT_runtime=False))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
