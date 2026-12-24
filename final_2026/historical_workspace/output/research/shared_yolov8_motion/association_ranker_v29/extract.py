import config as s
import importlib.util,json,time,torch,cv2,numpy as np
spec=importlib.util.spec_from_file_location('v29_encoder',s.ENCODER/'encoder.py');e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
def main():
 s.freeze();torch.set_num_threads(4);cv2.setNumThreads(1);torch.use_deterministic_algorithms(True);m=e.build();inventory=[]
 for phase in ['train','validation','evaluation']:
  for scene,info in s.split(phase).items():
   out=s.OUT/'features'/f'{phase}_{scene}.npz';meta=out.with_suffix('.json');cache=s.cache_path(phase,scene)
   if meta.exists():
    r=json.loads(meta.read_text());assert s.digest(out)==r['feature_sha256'] and s.digest(cache)==r['cache_sha256'];inventory.append(r);continue
   z=np.load(cache);boxes=z['boxes'];offsets=z['offsets'];v=np.zeros((len(boxes),512),np.float32);valid=np.zeros(len(boxes),bool);queue=[];indices=[];images=[];start=time.time()
   def flush():
    if not queue:return
    with torch.inference_mode():a=torch.nn.functional.normalize(m(torch.stack(queue)),dim=1).numpy().copy()
    assert a.shape==(len(indices),512) and np.isfinite(a).all();v[indices]=a;valid[indices]=np.linalg.norm(a,axis=1)>0;queue.clear();indices.clear()
   for f in range(1,info['validation_frames']+1):
    original=info['first_original_frame']+f-1;p=s.DATA/scene/'img1'/f'{original:06d}.jpg';image=cv2.imread(str(p));assert image is not None;images.append(dict(frame=f,original=original,sha256=s.digest(p)))
    for k in range(int(offsets[f-1]),int(offsets[f])):
     crop=e.crop(image,boxes[k,:4])
     if crop is not None:queue.append(e.preprocess(crop));indices.append(k)
     if len(queue)==64:flush()
    if f%50==0:print(phase,scene,f,'/',info['validation_frames'],'crops',int(offsets[f]),'seconds',round(time.time()-start),flush=True)
   flush();assert np.allclose(np.linalg.norm(v[valid],axis=1),1,atol=1e-5);out.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(out,reid=v,valid=valid,offsets=offsets);r=dict(phase=phase,scene=scene,frames=info['validation_frames'],detections=len(boxes),valid=int(valid.sum()),seconds=time.time()-start,cache_sha256=s.digest(cache),feature_sha256=s.digest(out),encoder_sha256=s.digest(e.WEIGHTS),images=images);s.save(meta,r);inventory.append(r);s.save(s.OUT/'feature_inventory.json',inventory);print('FEATURES COMPLETE',phase,scene,round(r['seconds']),flush=True)
if __name__=='__main__':main()
