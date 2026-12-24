import common as c
import numpy as np,torch,json,pickle,argparse,collections
from network import loss_rows
from fusion import load
from losses import group_loss
helper=c.module('v69_pack_helper',c.ROOT/'learned_relink_v64/train.py');read,pack=helper.read,helper.pack
def selection(m,legacy,scenes,groups):
 values=[]
 with torch.no_grad():
  for i in range(0,len(scenes),256):
   p,q,y=[v[i:i+256] for v in legacy];a,b=m(p,q);values.extend(loss_rows(torch.log(p[...,0].clamp_min(1e-8)/.8)+a,b,y).tolist())
  ss=np.array(scenes);vv=np.array(values);old=float(np.mean([vv[ss==s].mean() for s in sorted(set(scenes))]));new=collections.defaultdict(lambda:collections.defaultdict(list))
  # Per-scene batches, so scene-macro weights are not dominated by sequence04.
  for scene in sorted({r['scene'] for r in groups}):
   rr=[r for r in groups if r['scene']==scene];sums=collections.Counter();weights=collections.Counter()
   for i in range(0,len(rr),4):
    v=group_loss(m,rr[i:i+4])
    for k,count in [('row','row_count'),('column','column_count')]:sums[k]+=float(v[k])*v[count];weights[k]+=v[count]
   for k in ['row','column']:
    if weights[k]:new[k][scene]=sums[k]/weights[k]
  assert new['column'],'No selection rival columns'
 row=float(np.mean(list(new['row'].values())));col=float(np.mean(list(new['column'].values())))
 return dict(legacy_macroCE=old,new_row_macroCE=row,rival_column_macroCE=col,selection_objective=.4*old+.3*row+.3*col)
def main(seed):
 p=c.verify();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);inv=json.loads((c.OUT/'collection_lock.json').read_text())
 for phase in ['train','selection']:assert c.sha(c.OUT/(phase+'_groups.pkl'))==inv[phase]
 with (c.OUT/'train_groups.pkl').open('rb') as h:groups=pickle.load(h)
 with (c.OUT/'selection_groups.pkl').open('rb') as h:valgroups=pickle.load(h)
 rows=read(p['base_data']+p['V66_training']);data=pack(rows);legacyrows=read(p['legacy_selection']);val=pack(legacyrows);scenes=[r[3] for r in legacyrows];start=next(r for r in p['start_models'] if r['seed']==seed);cfg=p['training'];steps=(len(rows)+cfg['batch']-1)//cfg['batch'];draws=steps*cfg['new_groups_per_batch'];used=set()
 for arm in p['arms']:
  torch.manual_seed(seed);m,meta=load(start['path']);initial={k:v.clone() for k,v in m.state_dict().items()}
  for head in [m.motion,m.appearance,m.gate,m.no_match]:head.requires_grad_(True)
  params=[v for v in m.parameters() if v.requires_grad];opt=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=cfg['weight_decay']);m.eval();best=selection(m,val,scenes,valgroups);best_epoch=0;state={k:v.clone() for k,v in initial.items()};history=[dict(epoch=0,train_loss=None,**best)];updates=0;grads={};used=set()
  stream=torch.randperm(len(groups),generator=torch.Generator().manual_seed(seed+12345)).tolist()
  for epoch in range(1,cfg['epochs']+1):
   order=torch.randperm(len(rows),generator=torch.Generator().manual_seed(seed+10000*epoch));total=0.;m.train()
   for batch,ids in enumerate(order.split(cfg['batch'])):
    chosen=[stream[((epoch-1)*draws+batch*cfg['new_groups_per_batch']+j)%len(stream)] for j in range(cfg['new_groups_per_batch'])];used.update(chosen);pp,qq,y=[v[ids] for v in data];opt.zero_grad(set_to_none=True);dp,dq,detail=m(pp,qq,True);ce=loss_rows(torch.log(pp[...,0].clamp_min(1e-8)/.8)+dp,dq,y).mean();known=y>=0;anchor=detail['delta'][known].square().mean();gg=group_loss(m,[groups[j] for j in chosen]);loss=ce+cfg['new_row_weight']*gg['row']+cfg['anchor_penalty']*(anchor+gg['anchor'])
    if arm=='rival_ambiguous':loss=loss+cfg['column_weight']*gg['column']+cfg['ambiguous_weight']*gg['ambiguity']
    assert torch.isfinite(loss);loss.backward()
    for name,head in [('motion',m.motion),('appearance',m.appearance),('gate',m.gate),('no_match',m.no_match)]:grads[name]=max(grads.get(name,0.),float(sum(v.grad.square().sum() for v in head.parameters()).sqrt()))
    assert all(v.grad is None for v in m.base.parameters());torch.nn.utils.clip_grad_norm_(params,cfg['gradient_clip']);opt.step();updates+=1;total+=float(loss.detach())
   m.eval();vv=selection(m,val,scenes,valgroups);history.append(dict(epoch=epoch,train_loss=total/steps,**vv))
   if vv['selection_objective']<best['selection_objective']-1e-6:best=vv;best_epoch=epoch;state={k:v.detach().clone() for k,v in m.state_dict().items()}
   print('TRAIN',seed,arm,epoch,'selected',best_epoch,'objective',round(vv['selection_objective'],6),flush=True)
  assert all(grads[k]>0 for k in ['motion','appearance','gate','no_match']);assert all(torch.equal(v,initial[k]) for k,v in m.state_dict().items() if k.startswith('base.') or k.endswith(('_mean','_std')))
  path=c.OUT/'models'/arm/f's{seed}';path.mkdir(parents=True,exist_ok=True);c.write(path/'epochs.csv',history);torch.save(dict(state_dict=state,scaler=meta['scaler'],adaptive=True,seed=seed,best_epoch=best_epoch,base_path=meta['base_path'],plan_sha256=c.sha(c.OUT/'plan.json'),collection_sha256=inv),path/'best.pt');c.save(path/'summary.json',dict(seed=seed,arm=arm,epochs=cfg['epochs'],best_epoch=best_epoch,updates=updates,legacy_training_rows=len(rows),new_groups=len(groups),new_group_draws_per_epoch=draws,distinct_new_groups_used=len(used),gradient_max=grads,initial=history[0],best=best,base_and_scalers_frozen=True,selected_weights_changed=any(not torch.equal(v,initial[k]) for k,v in state.items()),executed_weights_changed=any(not torch.equal(v,initial[k]) for k,v in m.state_dict().items()),sha256=c.sha(path/'best.pt')));print('SELECTED',seed,arm,best_epoch,flush=True)
 c.verify()
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
