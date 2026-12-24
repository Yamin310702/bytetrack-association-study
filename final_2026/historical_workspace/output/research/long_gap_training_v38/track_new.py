"""Natural, GT-free tracking with validation-selected, frozen checkpoints."""
import common as c
import argparse,json,csv

def main(seed):
 plan=c.verify();c.setup();import torch,numpy as np
 from gap_tracker import Tracker
 from network import load,scorer
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 frozen=c.OUT/'models_frozen.json';assert c.sha(frozen)==json.loads((c.OUT/'models_lock.json').read_text())['sha256'];entries=json.loads(frozen.read_text());checks=[]
 for entry in entries:
  if entry['seed']!=seed:continue
  assert c.sha(entry['path'])==entry['sha256'];score=scorer(load(entry['path'])[0])
  for gap in [1,4]:
   variant=f'g{gap:02}_{entry["arm"]}_s{seed}'
   for info in [i for i in plan['inputs'] if i['phase']=='validation']:
    seq=info['sequence'];assert c.sha(info['cache'])==info['cache_sha256'] and c.sha(info['features'])==info['features_sha256'];z=np.load(info['cache']);v=np.load(info['features'])['reid'];t=Tracker(info['info']['fps'],'Learned',score,max_low_gap=gap);rows=[];frames=[]
    for f in range(1,info['info']['validation_frames']+1):
     lo,hi=z['offsets'][f-1:f+1];out=t.update(z['boxes'][lo:hi],v[lo:hi]);rows.extend([[ff,tid,x,y,x2-x,y2-y,s,-1,-1,-1] for ff,tid,x,y,x2,y2,s in out]);frames.append([f,int(hi-lo),len(out)])
    target=c.OUT/'tracking/validation/MOT17/trackers'/variant/'data'/f'{seq}.txt';assert not target.exists();target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('w',newline='') as h:csv.writer(h).writerows(rows)
    with target.with_suffix('.frames.csv').open('w',newline='') as h:w=csv.writer(h);w.writerow(['frame','detections','outputs']);w.writerows(frames)
    c.save(target.with_suffix('.json'),dict(prediction_sha256=c.sha(target),cache_sha256=info['cache_sha256'],features_sha256=info['features_sha256'],MLP_sha256=entry['sha256'],GT_used=False,augmentation=False,frames=len(frames),models_frozen_sha256=c.sha(frozen),variant=variant,seed=seed,gap=gap,arm=entry['arm']))
    checks.append(dict(variant=variant,scene=seq,frames=len(frames)));print('TRACK COMPLETE',variant,seq,flush=True)
 c.save(c.OUT/'completion'/f'tracking_s{seed}.json',checks);c.verify()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);main(p.parse_args().seed)
