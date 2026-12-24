import common as c
import torch,numpy as np,csv,json,argparse,shutil
from net import load
from network import load as rank_load,scorer
from tracker import Tracker
io=c.module('v59_original_inference_helpers',c.V58/'infer.py')
def main(seed):
 p=c.prepare();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);io.cv2.setNumThreads(1);root=c.OUT/'tracking/validation_development_half/MOT17/trackers';audits=[]
 assert json.loads((c.OUT/'parity'/f's{seed}.json').read_text())['epoch2_all_state_tensors_exact']
 for arm,oldarm in [('frozen','frozen'),('e02','det_only')]:
  for e in p['evaluation_inputs']:
   scene=e['sequence'];oldmethod=f'{oldarm}_s{seed}';method=f'{arm}_s{seed}';source=c.V58/'results/tracking/validation_development_half/MOT17/trackers'/oldmethod/'data'/f'{scene}.txt';meta=json.loads(source.with_suffix('.json').read_text());cp=c.V58/'results/cache'/oldmethod/f'{scene}.npz';assert c.sha(source)==meta['prediction_sha256'] and c.sha(cp)==meta['cache_sha256'];dest=root/method/'data'/f'{scene}.txt';dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest);cache=c.OUT/'cache'/method/f'{scene}.npz';cache.parent.mkdir(parents=True,exist_ok=True)
   if not cache.exists():cache.symlink_to(cp)
   assert c.sha(cache)==meta['cache_sha256'];c.save(dest.with_suffix('.json'),dict(prediction_sha256=c.sha(dest),cache_sha256=c.sha(cache),source=str(source),epoch2_model_tensor_parity=True,GT_runtime=False));audits.append(dict(seed=seed,arm=arm,scene=scene,frames=e['info']['validation_frames'],reused_verified_archive=True));print('REUSED',seed,arm,scene,flush=True)
 enc=c.module('v59_encoder',c.ENCODER/'encoder.py');encoder=enc.build();mi=next(r for r in p['models'] if r['seed']==seed);rank,_=rank_load(mi['path']);fn=scorer(rank)
 for arm in ['e01','e04','e08']:
  path=c.OUT/'models'/arm/f's{seed}'/'final.pt';assert c.sha(path)==json.loads(path.with_name('summary.json').read_text())['sha256'];m,_=load(path);before={k:v.clone() for k,v in m.detector.state_dict().items()};method=f'{arm}_s{seed}'
  for e in p['evaluation_inputs']:
   scene=e['sequence'];info=e['info'];t=Tracker(info['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');rows=[];chunks=[];features=[];offsets=[0]
   for f in range(1,info['validation_frames']+1):
    original=info['first_original_frame']+f-1;image,x,tr=io.letterbox(c.Path(e['GT']).parent.parent/'img1'/f'{original:06d}.jpg')
    with torch.inference_mode():boxes=io.decode(m.detector(x),tr);v=io.encode(enc,encoder,image,boxes)
    chunks.append(boxes);features.append(v);offsets.append(offsets[-1]+len(boxes))
    for ff,tid,x,y,x2,y2,score in t.update(boxes,v):rows.append([ff,tid,x,y,x2-x,y2-y,score,-1,-1,-1])
    if f%100==0:print('INFER',seed,arm,scene,f,flush=True)
   target=root/method/'data'/f'{scene}.txt';target.parent.mkdir(parents=True,exist_ok=True)
   with target.open('w',newline='') as h:csv.writer(h).writerows(rows)
   cp=c.OUT/'cache'/method/f'{scene}.npz';cp.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(cp,boxes=np.concatenate(chunks),reid=np.concatenate(features),offsets=np.array(offsets));c.save(target.with_suffix('.json'),dict(prediction_sha256=c.sha(target),model_sha256=c.sha(path),cache_sha256=c.sha(cp),GT_runtime=False));audits.append(dict(seed=seed,arm=arm,scene=scene,frames=info['validation_frames'],reused_verified_archive=False,cache_sha256=c.sha(cp)))
  assert all(torch.equal(v,before[k]) for k,v in m.detector.state_dict().items());print('ARM INFERENCE COMPLETE',seed,arm,flush=True)
 c.save(c.OUT/f'inference_s{seed}.json',audits);print('ALL INFERENCE COMPLETE',seed,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
