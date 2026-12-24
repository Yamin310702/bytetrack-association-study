import common as c
import torch,numpy as np,json,argparse,time
from net import load
io=c.module('v65_same_inference_helpers',c.V58/'infer.py')
def main(seed):
 p=c.prepare();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);io.cv2.setNumThreads(1);enc=c.module('v65_encoder',c.ENCODER/'encoder.py');encoder=enc.build();dm=next(r for r in p['detectors'] if r['seed']==seed);m,_=load(dm['path']);before={k:v.clone() for k,v in m.detector.state_dict().items()};checks=[]
 # Real forward parity before producing new data, not merely checkpoint filenames.
 for e in [e for e in p['inputs'] if e['seed']==seed]:
  with np.load(e['cache']) as z:
   for f in [1,min(100,e['info']['validation_frames'])]:
    orig=e['info']['first_original_frame']+f-1;image,x,tr=io.letterbox(c.Path(e['GT']).parent.parent/'img1'/f'{orig:06d}.jpg')
    with torch.inference_mode():boxes=io.decode(m.detector(x),tr);v=io.encode(enc,encoder,image,boxes)
    a,b=z['offsets'][f-1:f+1];assert boxes.shape==z['boxes'][a:b].shape and np.array_equal(boxes,z['boxes'][a:b]);assert v.shape==z['reid'][a:b].shape and np.array_equal(v,z['reid'][a:b]);checks.append(dict(scene=e['sequence'],frame=f,boxes_exact=True,OSNet_exact=True))
 print('PARITY',seed,'4 archived-frame probes exact',flush=True)
 for e in p['full_inputs']:
  scene=e['sequence'];frames=e['info']['validation_frames'];cp=c.OUT/'cache'/f's{seed}'/f'{scene}.npz';mp=cp.with_suffix('.json')
  if mp.exists():meta=json.loads(mp.read_text());assert c.sha(cp)==meta['cache_sha256'] and meta['model_sha256']==dm['sha256'];print('REUSE COMPLETE',seed,scene,flush=True);continue
  chunks=[];features=[];offsets=[0];start=time.time()
  for f in range(1,frames+1):
   image,x,tr=io.letterbox(c.Path(e['GT']).parent.parent/'img1'/f'{f:06d}.jpg')
   with torch.inference_mode():boxes=io.decode(m.detector(x),tr);v=io.encode(enc,encoder,image,boxes)
   chunks.append(boxes);features.append(v);offsets.append(offsets[-1]+len(boxes))
   if f%50==0:print('E4 CACHE',seed,scene,f,'/',frames,'seconds',round(time.time()-start,1),flush=True)
  cp.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(cp,boxes=np.concatenate(chunks),reid=np.concatenate(features),offsets=np.array(offsets));c.save(mp,dict(seed=seed,sequence=scene,frames=frames,first_original_frame=1,train_last_frame=p['train_boundaries'][scene],model_sha256=dm['sha256'],cache_sha256=c.sha(cp),encoder_weights_sha256=c.sha(c.ENCODER/'weights/osnet_x0_25_msmt17.pth'),box_rows=offsets[-1],seconds=time.time()-start,GT_runtime=False));print('CACHE COMPLETE',seed,scene,'rows',offsets[-1],flush=True)
 assert all(torch.equal(v,before[k]) for k,v in m.detector.state_dict().items());c.save(c.OUT/'inference_checks'/f's{seed}.json',dict(seed=seed,probes=checks,detector_unchanged=True,GT_runtime=False));print('ALL E4 CACHES COMPLETE',seed,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
