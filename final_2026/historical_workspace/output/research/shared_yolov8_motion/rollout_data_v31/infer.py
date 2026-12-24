import config as s
from tracker import Tracker
from network import load,scorer
import json,torch,numpy as np,csv,argparse

def main(phase,seed):
 torch.set_num_threads(1);entries=json.loads((s.OUT/'models_frozen.json').read_text());entry=next(r for r in entries if r['seed']==seed);assert s.digest(s.OUT/'models'/f's{seed}'/'best.pt')==entry['sha256'];m,_=load(entry['path']);score=scorer(m)
 if phase=='evaluation':assert s.digest(s.OUT/'validation_summary_frozen.json')==json.loads((s.OUT/'validation_lock.json').read_text())['sha256']
 root=s.OUT/'tracking'/phase;marker=root/'completion'/f's{seed}.json'
 if marker.exists():return
 checks=[]
 for scene,info in s.split(phase).items():
  z=np.load(s.cache_path(phase,scene));fp=s.OUT/'features'/f'{phase}_{scene}.npz';fm=json.loads(fp.with_suffix('.json').read_text());assert fm['cache_sha256']==s.digest(s.cache_path(phase,scene)) and fm['feature_sha256']==s.digest(fp);v=np.load(fp)['reid'];trackers={arm:Tracker(info['fps'],arm,score if arm=='Learned' else None) for arm in s.ARMS};exports={arm:[] for arm in s.ARMS}
  for f in range(1,info['validation_frames']+1):
   lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];emb=v[lo:hi]
   for arm,t in trackers.items():
    out=t.update(d,emb);exports[arm].extend([[ff,tid,x,y,x2-x,y2-y,ss,-1,-1,-1] for ff,tid,x,y,x2,y2,ss in out])
   if f%150==0:print(phase,seed,scene,f,flush=True)
  ref=np.loadtxt(s.previous.OUT/'tracking'/phase/'MOT17/trackers/s20261201_r640_KF/data'/f'{scene}.txt',delimiter=',',ndmin=2);a=np.array(exports['IoU'],float);assert a.shape==ref.shape and a.tobytes()==ref.tobytes()
  for arm,rows in exports.items():
   p=root/'MOT17/trackers'/f's{seed}_r640_{arm}'/'data'/f'{scene}.txt';p.parent.mkdir(parents=True,exist_ok=True)
   with p.open('w',newline='') as out:csv.writer(out).writerows(rows)
   s.save(p.with_suffix('.json'),dict(prediction_sha256=s.digest(p),MLP_checkpoint_sha256=entry['sha256'],detector_cache_sha256=s.digest(s.cache_path(phase,scene)),feature_cache_sha256=s.digest(fp),GT_used=False))
  checks.append(dict(scene=scene,IoU_byte_exact_V24=True,fresh_changed_histories_and_gallery=True))
 s.save(marker,dict(seed=seed,phase=phase,checks=checks));print('ASSOCIATION INFERENCE COMPLETE',phase,seed,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=['validation','evaluation'],required=True);p.add_argument('--seed',type=int,choices=s.SEEDS,required=True);a=p.parse_args();main(a.phase,a.seed)
