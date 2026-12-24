"""New-sequence E4 forwards: no GT reads, same boxes/features used by the model pair."""
import common as c
import torch,numpy as np,json,argparse,time,hashlib
from net import load
io=c.module('v67_same_detection_helpers',c.V58/'infer.py')
def main(seed):
 p=c.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);io.cv2.setNumThreads(1);enc=c.module('v67_encoder',c.ENCODER/'encoder.py');encoder=enc.build();di=next(r for r in p['detectors'] if r['seed']==seed);m,_=load(di['path']);before={k:v.clone() for k,v in m.detector.state_dict().items()};probes=[];old=json.loads((c.V66/'results/plan.json').read_text())
 for e in [e for e in old['inputs'] if e['seed']==seed]:
  with np.load(e['cache']) as z:
   f=1;orig=e['info']['first_original_frame'];image,x,tr=io.letterbox(c.Path(e['GT']).parent.parent/'img1'/f'{orig:06d}.jpg')
   with torch.inference_mode():boxes=io.decode(m.detector(x),tr);v=io.encode(enc,encoder,image,boxes)
   a,b=z['offsets'][:2];assert np.array_equal(boxes,z['boxes'][a:b]) and np.array_equal(v,z['reid'][a:b]);probes.append(dict(sequence=e['sequence'],boxes_and_OSNet_exact=True))
 for s in json.loads((c.OUT/'readiness.json').read_text())['sequences']:
  seq=s['sequence'];path=c.OUT/'cache'/f's{seed}'/f'{seq}.npz';mp=path.with_suffix('.json')
  if mp.exists():meta=json.loads(mp.read_text());assert c.sha(path)==meta['sha256'] and meta['detector_sha256']==di['sha256'];continue
  chunks=[];features=[];offsets=[0];chain=hashlib.sha256();start=time.time()
  for f in range(1,s['frames']+1):
   imagepath=c.DATA/'train'/seq/'img1'/f'{f:08d}.jpg';chain.update(bytes.fromhex(c.sha(imagepath)));image,x,tr=io.letterbox(imagepath);assert image.shape[:2]==(s['height'],s['width'])
   with torch.inference_mode():boxes=io.decode(m.detector(x),tr);v=io.encode(enc,encoder,image,boxes)
   chunks.append(boxes);features.append(v);offsets.append(offsets[-1]+len(boxes))
   if f%100==0:print('CACHE',seed,seq,f,'/',s['frames'],'seconds',round(time.time()-start,1),flush=True)
  path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,boxes=np.concatenate(chunks),reid=np.concatenate(features),offsets=np.array(offsets));c.save(mp,dict(sha256=c.sha(path),detector_sha256=di['sha256'],OSNet_sha256=p['components'][0]['sha256'],seed=seed,sequence=seq,frames=s['frames'],image_hash_chain=chain.hexdigest(),GT_read=False));print('CACHE COMPLETE',seed,seq,flush=True)
 assert all(torch.equal(v,before[k]) for k,v in m.detector.state_dict().items());c.save(c.OUT/'cache_checks'/f's{seed}.json',dict(detector_unchanged=True,probes=probes,GT_read=False));print('ALL CACHES COMPLETE',seed,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
