"""Read-only detailed trace around the two causally implicated actions."""
from boot import *
import numpy as np,torch
from fusion import load as base_load,scorer
from model import load,choose
from tracker import Tracker
from proposals import propose
from assignment import iou_matrix
from matching_geometry import hold_observed_size
from features import make,assign

def main():
 p=c.verify();torch.set_num_threads(1);e=next(r for r in p['inputs'] if r['seed']==SEED and r['sequence']=='MOT17-13-FRCNN');info=e['info'];offset=info['first_original_frame']-1
 base,_=base_load(next(r['path'] for r in p['models'] if r['seed']==SEED));fn=scorer(base);m,_=load(c.OUT/'models'/f's{SEED}'/'best.pt')
 with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
 gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);owner=c.module('v75_detail_owner',ROOT/'recovery_failure_audit_v43/labels.py').owner;details=[];stages=[]
 for arm in ['V71','V74']:
  t=Tracker(info['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');context={}
  def policy(tt,pred,d,v,ut,ud,out):return choose(m,propose(tt,pred,d,v,ut,ud,out,fn),anti=True)
  t.late_policy=policy if arm=='V74' else None
  def observe(f,stage,pool,indices,pf,qf,mask,prior,allowed,gallery):
   if f not in list(range(3,15))+[40,71,72,73,74,77]:return
   d=context['d'];v=context['v'];pred=[]
   for tr in pool:
    b=tr.filter.box();pred.append(hold_observed_size(b,tr.box) if tr.confirmed and tr.state=='lost' else b)
   ov=iou_matrix(pred,d[indices,:4]);dp,dq=fn(pf,qf);reward=prior.copy();reward[mask]+=(dp-dq[:,None])[mask];pairs=dict(assign(reward,allowed))
   for i,tr in enumerate(pool):
    # Focus on all detections geometrically overlapping either audited GT.
    gg=gt[(gt[:,0]==f+offset)&np.isin(gt[:,1],[155,161] if f<20 else [65,142])];bb=gg[:,2:6].copy();bb[:,2:]+=bb[:,:2]
    overlaps=iou_matrix(d[indices,:4],bb) if len(bb) else np.zeros((len(indices),0))
    for j,k in enumerate(indices):
     if not len(bb) or overlaps[j].max()<.5:continue
     if tr.id not in ([5,7,14,18,19] if arm=='V74' else [5,7,15,19]) and not allowed[i,j]:continue
     stages.append(dict(arm=arm,frame=f,original_frame=f+offset,stage=stage,track_id=tr.id,det_index=k,score=float(d[k,4]),target_GT=owner(d[k,:4],gt[gt[:,0]==f+offset]),overlapping_GT=gg[overlaps[j]>=.5,1].astype(int).tolist(),gap=f-tr.last_seen-1,confirmed=tr.confirmed,predicted_IoU=float(ov[i,j]),allowed=bool(allowed[i,j]),reward=float(reward[i,j]),selected=pairs.get(i)==j,assigned_det=indices[pairs[i]] if i in pairs else None))
  t.observer=observe
  rows=[]
  for f in range(1,info['validation_frames']+1):
   lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi];context.update(d=d,v=v);start=len(t.events);out=t.update(d,v)
   rows.extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in out])
   if f in list(range(2,15))+[28,40,71,72,73,74,77]:
    for tr in t.tracks:
     if tr.id not in ([5,14,18,95] if arm=='V74' else [5,15,19,96]):continue
     details.append(dict(arm=arm,frame=f,original_frame=f+offset,track_id=tr.id,last_seen=tr.last_seen,state=tr.state,confirmed=tr.confirmed,box=tr.box.tolist(),filter_box=tr.filter.box().tolist(),history=[dict(frame=ff,GT=owner(b,gt[gt[:,0]==ff+offset]),box=b.tolist(),score=sc) for ff,b,sc in tr.history]))
  b=np.loadtxt(archive('V71' if arm=='V71' else 'anti_handoff',e['sequence']),delimiter=',',ndmin=2);a=np.asarray(rows);assert a.shape==b.shape and a.tobytes()==b.tobytes()
 c.save(OUT/'state_detail.json',details);c.save(OUT/'stage_detail.json',stages);c.save(OUT/'detail_checks.json',dict(observer_original_outputs_exact=True,decisions_GT_free=True,no_model_change=True));c.verify()
if __name__=='__main__':main()
