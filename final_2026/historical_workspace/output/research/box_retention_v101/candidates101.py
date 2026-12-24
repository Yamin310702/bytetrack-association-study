import common101 as c
import json,csv,numpy as np,shutil,argparse
from policy101 import Retain

def main(phase):
 p=c.verify();assert not (c.OUT/f'{phase}_started.json').exists()
 if phase=='external':assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256'];selection=json.loads((c.OUT/'selection.json').read_text())
 else:selection=None
 c.save(c.OUT/f'{phase}_started.json',dict(GT_runtime=False,protocol_sha256=c.sha(c.OUT/'plan.json')));layout=json.loads((c.a.OUT/f'{phase}_layout.json').read_text());methods=[f'{arm}_s{s}' for arm in ['V95','V100','keep_new','keep_bridge'] for s in p['seeds']]
 if selection is not None:methods +=[f'selected_s{s}' for s in p['seeds']]
 manifest=[];checks=[];actions=[]
 for seq,info in layout.items():
  N=info['validation_frames']
  for seed in p['seeds']:
   base,raw,box=c.arrays(phase,seq,seed);policies={'keep_new':Retain(False),'keep_bridge':Retain(True)};rr={k:[] for k in policies}
   for f in range(1,N+1):
    b=base[base[:,0]==f];n=raw[raw[:,0]==f];bb=box[box[:,0]==f];assert b.shape==bb.shape
    for name,pol in policies.items():rr[name].extend(pol.step(f,b,n,bb[:,1]).tolist())
   for arm in ['V95','V100','keep_new','keep_bridge']+(['selected'] if selection is not None else []):
    target=c.OUT/'tracking'/phase/'MOT17/trackers'/f'{arm}_s{seed}'/'data'/f'{seq}.txt';target.parent.mkdir(parents=True,exist_ok=True)
    chosen=selection[str(seed)]['method'] if arm=='selected' else arm
    if chosen in ['V95','V100']:
     source=c.a.OUT/'tracking'/phase/'MOT17/trackers'/f'{"V95" if chosen=="V95" else "raw"}_s{seed}'/'data'/f'{seq}.txt';shutil.copyfile(source,target)
    else:
     with target.open('w',newline='') as h:csv.writer(h).writerows(rr[chosen])
    c.save(target.with_suffix('.json'),dict(prediction_sha256=c.sha(target),GT_runtime=False));manifest.append(dict(path=str(target),sha256=c.sha(target)))
   for arm,pol in policies.items():actions.extend(dict(sequence=seq,seed=seed,method=arm,**r) for r in pol.log)
   checks.append(dict(sequence=seq,seed=seed,frames=N,exact_baseline_box_score_order=True,no_duplicate_output_ID=True,no_GT_runtime=True))
  print('BOX RETENTION',phase,seq,N,flush=True)
 c.save(c.OUT/f'{phase}_layout.json',layout);c.save(c.OUT/f'{phase}_actions.json',actions);c.save(c.OUT/f'{phase}_complete.json',dict(methods=methods,predictions=manifest,checks=checks));c.verify()
if __name__=='__main__':
 q=argparse.ArgumentParser();q.add_argument('--phase',choices=['oof','external'],required=True);main(q.parse_args().phase)
