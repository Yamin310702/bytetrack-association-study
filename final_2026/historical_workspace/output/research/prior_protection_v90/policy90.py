"""Original GT-free candidate policy; new residual magnitude rule only."""
import numpy as np,torch
from memory84 import candidate_group
from net88 import token,tensors
from net90 import bounded_increment
def policy(model,ctx,stats):
 def call(t,stage,pool,indices,ov,pred,d,v,reward,allowed):
  groups=[];loc=[];queries=[]
  for i,q in enumerate(pool):
   if not q.confirmed:continue
   g=candidate_group(t,q,indices,d,v,pred)
   if g is None or q.id not in t.motion_tokens:stats['no_memory_or_token']+=1;continue
   if not all(indices[j] in g['indices'] for j in np.flatnonzero(allowed[i])):stats['incomplete_graph_fallback']+=1;continue
   tok=t.motion_tokens[q.id];assert tok['frame']==q.last_seen<t.frame;groups.append(g);loc.append(i);queries.append(q)
  if not groups:return reward,allowed
  with torch.inference_mode():current,norm=token(ctx['feature'],[q.box for q in queries],ctx['transform'])
  rr=[]
  for n,(g,i,q) in enumerate(zip(groups,loc,queries)):
   keys=g['indices'];rr.append(dict(**{k:g[k] for k in ['memory','quality','candidates','geometry']},old_roi=t.motion_tokens[q.id]['roi'].numpy(),current_roi=current[n].numpy(),norm=norm[n].numpy(),dt=(t.frame-q.last_seen)/t.fps,gap=t.frame-q.last_seen-1,source_box=q.box.copy(),kf_centre=q.filter.x[:2].copy(),prediction_wh=pred[q.id][2:]-pred[q.id][:2],candidate_boxes=d[keys,:4],base_reward=np.array([reward[i,indices.index(k)] for k in keys],np.float32),allowed=np.array([allowed[i,indices.index(k)] for k in keys])))
  with torch.inference_mode():raw=model(**tensors(rr))['raw_residual'].numpy()
  for n,(g,i,q) in enumerate(zip(groups,loc,queries)):
   for j,k in enumerate(g['indices']):
    col=indices.index(k)
    if allowed[i,col]:
     prior=float(reward[i,col]);delta=float(raw[n,j]);inc=.25*delta if model.variant=='loss_only' else float(bounded_increment(prior,delta,model.scale,model.kappa));reward[i,col]+=inc;stats['scored_edges']+=1
     if model.variant!='loss_only':assert np.sign(reward[i,col])==np.sign(prior);stats['bounded_sign_checked']+=1
   stats['active_queries' if t.frame-q.last_seen-1==0 else 'lost_queries']+=1
  return reward,allowed
 return call
