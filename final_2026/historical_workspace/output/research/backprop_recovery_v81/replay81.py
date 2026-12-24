import bootstrap81 as b
import torch,numpy as np,csv,json
from network81 import load
from fusion import load as loadbase,scorer
from tracker import Tracker
from proposals import propose
import context_features as ctx

def make_policy(fn,m,actions,seed,seq,arm):
 def policy(t,pred,d,v,ut,ud,out):
  rr=propose(t,pred,d,v,ut,ud,out,fn)
  if not rr:return []
  xx=np.stack([np.r_[r['features'],ctx.make(t,pred,d,v,r['track_id'],r['det_index'])] for r in rr]).astype(np.float32)
  with torch.no_grad():z=m(torch.tensor(xx));s=z.sigmoid();valid=(s[:,0]>=.8)&(s[:,1]<=.2);score=z[:,0]-z[:,1];score[~valid]=-torch.inf
  if not valid.any():return []
  k=int(score.argmax());r=rr[k];assert r['track_id'] not in ut and r['det_index'] not in ud;actions.append(dict(seed=seed,sequence=seq,arm=arm,frame=t.frame,track_id=r['track_id'],det_index=r['det_index'],safe=float(s[k,0]),risk=float(s[k,1])));return [(r['track_id'],r['det_index'])]
 return policy

def main():
 plan=b.verify();p=b.c.verify();torch.set_num_threads(1);checks=[];actions=[];methods=[];layout={}
 for seed in plan['seeds']:
  base,_=loadbase(next(x['path'] for x in p['models'] if x['seed']==seed));fn=scorer(base);folder=b.OUT/'models'/f's{seed}';diag,_=load(folder/'diagnostic.pt');sel=load(folder/'selected.pt')[0] if (folder/'selected.pt').exists() else None
  for e in p['full_inputs']:
   seq=e['sequence'];info=e['info'];first=p['train_boundaries'][seq]+1;last=info['validation_frames'];ce=next(x for x in p['cached_E4'] if x['sequence']==seq and x['seed']==seed);assert b.sha(ce['path'])==ce['sha256']
   with np.load(ce['path']) as zz:z={k:zz[k] for k in zz.files}
   layout[seq]=dict(validation_frames=last-first+1,first_original_frame=info['first_original_frame']+first-1);baseline=None
   for arm,m in [('V71',None),('trained_diagnostic',diag),('safety_selected',sel)]:
    if arm=='safety_selected' and m is None:rows=baseline.copy();runtime=False
    else:
     t=Tracker(info['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');t.context_memory={};t.late_policy=make_policy(fn,m,actions,seed,seq,arm) if m is not None else None;rows=[];runtime=True
     for f in range(1,last+1):
      lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi];out=t.update(d,v)
      if f>=first:rows.extend([[ff-first+1,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in out])
      ctx.remember(t,d,v);t.events=[]
    exact=None
    if arm=='V71':
     ref=b.V73/'results/label_tracking/selection/MOT17/trackers'/f'baseline_s{seed}'/'data'/f'{seq}.txt';aa=np.asarray(rows);bb=np.loadtxt(ref,delimiter=',',ndmin=2);exact=aa.shape==bb.shape and aa.tobytes()==bb.tobytes();assert exact;baseline=rows.copy()
    name=f'{arm}_s{seed}';path=b.OUT/'tracking/validation/MOT17/trackers'/name/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as h:csv.writer(h).writerows(rows)
    b.save(path.with_suffix('.json'),dict(prediction_sha256=b.sha(path),GT_runtime=False,trained_weights_active=m is not None,explicit_fallback=arm=='safety_selected' and m is None));checks.append(dict(seed=seed,sequence=seq,arm=arm,frames=last,measured_frames=last-first+1,baseline_archive_exact=exact,actual_replay=runtime,trained_weights_active=m is not None));methods.append(name);print('REPLAY',checks[-1],flush=True)
 b.save(b.OUT/'methods.json',list(dict.fromkeys(methods)));b.save(b.OUT/'layout.json',layout);b.save(b.OUT/'replay_checks.json',checks);b.save(b.OUT/'actions.json',actions);b.verify()
if __name__=='__main__':main()
