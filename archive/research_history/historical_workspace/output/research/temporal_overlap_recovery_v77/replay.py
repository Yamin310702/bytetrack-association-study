import boot as b
import torch,numpy as np,csv,json
from fusion import load as loadbase,scorer
from model import load as loadold
from net import load
from tracker import Tracker
from policy import policy
import context_features as ctx
def main():
 p=b.verify();torch.set_num_threads(1);checks=[];actions=[];methods=[]
 for seed in p['seeds']:
  base,_=loadbase(next(r['path'] for r in p['models'] if r['seed']==seed));fn=scorer(base);old,_=loadold(b.c.OUT/'models'/f's{seed}'/'best.pt');models={'V76':loadold(b.V76/'results/models'/f's{seed}'/'best.pt')[0],**{arm:load(b.OUT/'models'/arm/f's{seed}'/'best.pt')[0] for arm in ['temporal','context']}}
  for e in [r for r in p['inputs'] if r['seed']==seed]:
   assert b.sha(e['cache'])==e['cache_sha256']
   with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
   seq=e['sequence']
   for arm in ['V71','V74','V76','temporal','context']:
    t=Tracker(e['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');t.context_memory={};dimension={'V76':30,'temporal':46,'context':54}.get(arm,30);normal=None if arm=='V71' else policy(fn,old,models.get(arm),dimension);rows=[]
    def logged(tt,pred,d,v,ut,ud,out):
     pairs=normal(tt,pred,d,v,ut,ud,out)
     for tid,k in pairs:actions.append(dict(seed=seed,sequence=seq,arm=arm,frame=tt.frame,original_frame=tt.frame+e['info']['first_original_frame']-1,track_id=tid,det_index=k))
     return pairs
    t.late_policy=logged if normal is not None else None
    for f in range(1,e['info']['validation_frames']+1):
     lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi];rows.extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in t.update(d,v)]);ctx.remember(t,d,v);t.events=[]
    exact=None
    if arm in ['V71','V74','V76']:
     ref=b.V76/'results/tracking/validation_development_half/MOT17/trackers'/f"{'veto' if arm=='V76' else arm}_s{seed}"/'data'/f'{seq}.txt';aa=np.asarray(rows);bb=np.loadtxt(ref,delimiter=',',ndmin=2);exact=aa.shape==bb.shape and aa.tobytes()==bb.tobytes();assert exact
    method=f'{arm}_s{seed}';path=b.OUT/'tracking/validation_development_half/MOT17/trackers'/method/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as h:csv.writer(h).writerows(rows)
    b.save(path.with_suffix('.json'),dict(prediction_sha256=b.sha(path),GT_runtime=False));checks.append(dict(seed=seed,sequence=seq,arm=arm,archive_exact=exact));methods.append(method);print('REPLAY',method,seq,flush=True)
 b.save(b.OUT/'methods.json',list(dict.fromkeys(methods)));b.save(b.OUT/'replay_checks.json',checks);b.save(b.OUT/'actions.json',actions);b.verify()
if __name__=='__main__':main()
