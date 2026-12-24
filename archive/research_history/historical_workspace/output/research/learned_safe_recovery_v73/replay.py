import common as c
import torch,numpy as np,json,csv
from fusion import load as load_base,scorer
from model import load,choose
from tracker import Tracker
from proposals import propose
def main():
 p=c.verify();torch.set_num_threads(1);checks=[];methods=[];actions=[]
 for seed in p['seeds']:
  base,_=load_base(next(r['path'] for r in p['models'] if r['seed']==seed));fn=scorer(base);recovery,_=load(c.OUT/'models'/f's{seed}'/'best.pt')
  for e in [r for r in p['inputs'] if r['seed']==seed]:
   with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
   seq=e['sequence']
   for arm in ['V71','safe_only','anti_handoff']:
    t=Tracker(e['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');rows=[]
    def policy(tt,pred,d,v,ut,ud,out):
     proposals=propose(tt,pred,d,v,ut,ud,out,fn);pairs=choose(recovery,proposals,anti=arm=='anti_handoff')
     for tid,k in pairs:actions.append(dict(seed=seed,sequence=seq,arm=arm,frame=tt.frame,original_frame=tt.frame+e['info']['first_original_frame']-1,track_id=tid,det_index=k))
     return pairs
    t.late_policy=None if arm=='V71' else policy
    for f in range(1,e['info']['validation_frames']+1):
     lo,hi=z['offsets'][f-1:f+1];rows.extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in t.update(z['boxes'][lo:hi],z['reid'][lo:hi])])
    exact=None
    if arm=='V71':
     a=np.asarray(rows);b=np.loadtxt(c.V71/'results/tracking/validation_development_half/MOT17/trackers'/f'preserve_rejection_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);exact=a.shape==b.shape and a.tobytes()==b.tobytes();assert exact
    name=f'{arm}_s{seed}';path=c.OUT/'tracking/validation_development_half/MOT17/trackers'/name/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as h:csv.writer(h).writerows(rows)
    c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),GT_runtime=False));methods.append(name);checks.append(dict(seed=seed,sequence=seq,arm=arm,baseline_archive_exact=exact));print('REPLAY',name,seq,flush=True)
 c.save(c.OUT/'methods.json',list(dict.fromkeys(methods)));c.save(c.OUT/'replay_checks.json',checks);c.save(c.OUT/'recovery_actions.json',actions);c.verify()
if __name__=='__main__':main()
