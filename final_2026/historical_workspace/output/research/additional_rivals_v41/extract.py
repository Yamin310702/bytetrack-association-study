"""Frozen extraction: images and original caches only; never loads GT."""
import common as c
import sys,argparse,json,time,hashlib,importlib.util

def main(scene):
 p=c.verify();info=next(e for e in p['inputs'] if e['sequence']==scene)
 for e in [p['frozen_detector'],p['frozen_encoder']]:assert c.sha(e['path'])==e['sha256']
 for key in ['prefix_cache','prefix_features']:assert c.sha(info[key])==info[key+'_sha256']
 # Legacy checkpoint loader has its own module named common; isolate this runner's namespace.
 sys.modules.pop('common',None)
 sys.path[:]=[p for p in sys.path if c.Path(p or '.').resolve()!=c.HERE]
 sys.path.insert(0,str(c.ROOT/'modular_bytetrack/yolov8n_study/deps'))
 sys.path.insert(0,str(c.ROOT/'shared_yolov8_motion/resolution_v12'));import infer_res as det
 sys.path.insert(0,str(c.ROOT/'shared_yolov8_motion/professor_ablation_v15'));import protocol
 import torch,numpy as np,cv2
 spec=importlib.util.spec_from_file_location('v41_encoder',c.ROOT/'neural_recovery_reid/encoder.py');enc=importlib.util.module_from_spec(spec);spec.loader.exec_module(enc)
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1)
 model,_=protocol.load(p['frozen_detector']['path']);model.eval().requires_grad_(False);encoder=enc.build();assert not any(q.requires_grad for q in model.parameters()) and not any(q.requires_grad for q in encoder.parameters());z=np.load(info['prefix_cache']);oldboxes=z['boxes'];oldoffsets=z['offsets'];oldv=np.load(info['prefix_features'])['reid'];start=info['collection_start_original'];assert len(oldoffsets)==start and len(oldv)==len(oldboxes)
 def forward(frame,known_boxes=None):
  path=c.Path(info['images'])/f'{frame:06d}.jpg';tensor,tr=det.letterbox(path,640);image=cv2.imread(str(path));assert image.shape[:2]==(info['info']['height'],info['info']['width'])
  with torch.inference_mode():
   if known_boxes is None:
    raw=model.detector(tensor);pred=raw[0] if isinstance(raw,(tuple,list)) else raw;boxes=det.decode(pred,tr,.1)
   else:boxes=known_boxes
   v=np.zeros((len(boxes),512),np.float32);queue=[];indices=[]
   for k,b in enumerate(boxes):
    crop=enc.crop(image,b[:4])
    if crop is not None:queue.append(enc.preprocess(crop));indices.append(k)
   for a in range(0,len(queue),64):v[indices[a:a+64]]=torch.nn.functional.normalize(encoder(torch.stack(queue[a:a+64])),dim=1).numpy()
  assert np.isfinite(boxes).all() and np.isfinite(v).all();return boxes,v,c.sha(path)
 parity=[]
 for f in sorted(set([1,(start-1)//2,start-1])):
  lo,hi=oldoffsets[f-1:f+1];b,v,_=forward(f);ref=oldboxes[lo:hi];assert b.shape==ref.shape;err=float(torch.from_numpy(b-ref).abs().max()) if len(b) else 0.;assert err<=.001,(scene,f,'box parity',err)
  _,v,_=forward(f,ref);verr=float(torch.from_numpy(v-oldv[lo:hi]).abs().max()) if len(v) else 0.;assert verr<=1e-5,(scene,f,'feature parity',verr);parity.append(dict(original_frame=f,detector_max_abs=err,descriptor_max_abs=verr));print('PREFIX PARITY',scene,f,err,verr,flush=True)
 chunks=[oldboxes];vectors=[oldv];offsets=oldoffsets.tolist();imagehash=hashlib.sha256();frames=[];began=time.time()
 for f in range(start,info['info']['validation_frames']+1):
  b,v,h=forward(f);chunks.append(b);vectors.append(v);offsets.append(offsets[-1]+len(b));imagehash.update(bytes.fromhex(h));frames.append(dict(original_frame=f,image_sha256=h,detections=len(b)));n=f-start+1
  if n%25==0 or f==info['info']['validation_frames']:
   prog=dict(sequence=scene,new_frames=n,total_new_frames=info['info']['validation_frames']-start+1,seconds=time.time()-began,detections_new=offsets[-1]-len(oldboxes));c.save(c.OUT/'progress'/f'{scene}.json',prog);print('EXTRACT',scene,n,'/',prog['total_new_frames'],'seconds',round(prog['seconds']),flush=True)
 path=c.Path(info['cache']);path.parent.mkdir(parents=True,exist_ok=True);b=np.concatenate(chunks);v=np.concatenate(vectors);assert b[:len(oldboxes)].tobytes()==oldboxes.tobytes() and v[:len(oldv)].tobytes()==oldv.tobytes();tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,boxes=b,reid=v,offsets=np.array(offsets,np.int64));tmp.replace(path);c.save(path.with_suffix('.json'),dict(sha256=c.sha(path),sequence=scene,frames=info['info']['validation_frames'],new_frames=len(frames),new_start=start,new_detections=len(b)-len(oldboxes),detections=len(b),prefix_reused_numeric_byte_exact=True,prefix_parity=parity,images=frames,image_sha256_chain=imagehash.hexdigest(),detector_sha256=p['frozen_detector']['sha256'],encoder_sha256=p['frozen_encoder']['sha256'],GT_read=False,seconds=time.time()-began));c.verify();print('EXTRACTION COMPLETE',scene,len(frames),'new frames',flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--scene',required=True);main(a.parse_args().scene)
