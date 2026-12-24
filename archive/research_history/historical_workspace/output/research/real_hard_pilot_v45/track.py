import common as c
import json,argparse,csv

def main(seed):
 p=c.verify();c.setup();import numpy as np,torch
 from gap_tracker import Tracker
 from network import load,scorer
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);f=c.OUT/'models_frozen.json';assert c.sha(f)==json.loads((c.OUT/'model_lock.json').read_text())['sha256'];entries=json.loads(f.read_text())
 for entry in entries:
  if entry['seed']!=seed:continue
  assert c.sha(entry['path'])==entry['sha256'];score=scorer(load(entry['path'])[0]);variant=f'{entry["role"]}_{entry["arm"]}_s{seed}'
  for e in p['inputs']:
   assert c.sha(e['cache'])==e['cache_sha256'] and c.sha(e['features'])==e['features_sha256'];loaded=np.load(e['cache']);z={k:loaded[k] for k in loaded.files};loaded.close();v=np.load(e['features'])['reid'];t=Tracker(e['info']['fps'],'Learned',score,max_low_gap=4);rows=[];frames=[]
   for frame in range(1,e['info']['validation_frames']+1):
    a,b=z['offsets'][frame-1:frame+1];out=t.update(z['boxes'][a:b],v[a:b]);rows.extend([[f,tid,x,y,x2-x,y2-y,s,-1,-1,-1] for f,tid,x,y,x2,y2,s in out]);frames.append([frame,int(b-a),len(out)])
   dest=c.OUT/'tracking/validation/MOT17/trackers'/variant/'data'/f'{e["sequence"]}.txt';dest.parent.mkdir(parents=True,exist_ok=True)
   with dest.open('w',newline='') as h:csv.writer(h).writerows(rows)
   c.save(dest.with_suffix('.json'),dict(prediction_sha256=c.sha(dest),frames=len(frames),GT_used=False,augmentation=False,cache_sha256=e['cache_sha256'],model_sha256=entry['sha256'],model_frozen_lock=c.sha(f),role=entry['role'],arm=entry['arm'],seed=seed,max_low_gap=4));print('TRACKED',variant,e['sequence'],flush=True)
 c.save(c.OUT/'completion'/f'tracking_{seed}.json',dict(complete=True,seed=seed))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
