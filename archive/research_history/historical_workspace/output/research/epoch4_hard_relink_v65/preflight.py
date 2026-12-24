"""No-GT parity test of recomputed mining features before collecting fresh data."""
import common as c
import numpy as np,torch
from relink_tracker import Tracker
from features import make
from assignment import iou_matrix
from matching_geometry import hold_observed_size
from network import load,scorer
from mining import mining_mask
def main():
 p=c.prepare();torch.set_num_threads(1);counts=dict(frames=0,callbacks=0,eligible_rows=0)
 for e in [r for r in p['inputs'] if r['seed']==p['seeds'][0]]:
  m,_=load(p['rank_models'][0]['path']);fn=scorer(m)
  with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
  def observe(frame,stage,pool,indices,pf,qf,mask,prior,allowed,gallery):
   if stage!='relink':return
   pred={s.id:hold_observed_size(s.filter.box(),s.box) if s.state=='lost' else s.filter.box() for s in pool};ov=iou_matrix([pred[s.id] for s in pool],d[indices,:4]);rp,rq,_,rm=make(pool,indices,d,v,pred,gallery,frame,e['info']['fps'],ov,allowed);assert np.array_equal(rp,pf) and np.array_equal(rq,qf) and np.array_equal(rm,mask)
   ev=[x for x in t.events if x['frame']==frame and x['stage']!='birth'];out=[[frame,x['track_id'],*d[x['det_index'],:4],d[x['det_index'],4]] for x in ev];broad=mining_mask(pool,indices,d,v,gallery,out);assert (~allowed|broad).all();counts['callbacks']+=1;counts['eligible_rows']+=int(mask.any(1).sum())
  t=Tracker(e['info']['fps'],'Learned',fn,observer=observe,max_low_gap=4,relink_enabled=True);plain=Tracker(e['info']['fps'],'Learned',fn,max_low_gap=4,relink_enabled=True)
  for f in range(1,e['info']['validation_frames']+1):
   a,b=z['offsets'][f-1:f+1];d=np.asarray(z['boxes'][a:b],float);v=z['reid'][a:b];x=np.asarray(t.update(d,v));y=np.asarray(plain.update(d,v));assert x.shape==y.shape and x.tobytes()==y.tobytes();counts['frames']+=1
 assert counts['callbacks']>0 and counts['eligible_rows']>0;c.save(c.OUT/'preflight.json',dict(**counts,feature_recomputation_exact=True,mining_superset_verified=True,observer_output_exact=True,GT_used=False));print(counts,flush=True)
if __name__=='__main__':main()
