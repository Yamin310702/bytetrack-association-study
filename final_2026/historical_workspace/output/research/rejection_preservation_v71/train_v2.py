import common as c
import retarget as rt
import torch,numpy as np,json,pickle,argparse,collections
from fusion import load
from network import loss_rows
from losses import group_loss,reject_loss
old=c.module('v71_legacy_selection_helper',c.V69/'train.py');read,pack=old.read,old.pack
def validate(m,legacy,scenes,groups,rejects):
 v=old.selection(m,legacy,scenes,groups);total=collections.Counter();macros=[]
 with torch.no_grad():
  for scene in sorted({r['scene'] for r in rejects}):
   rr=[r for r in rejects if r['scene']==scene];weighted=0.;nr=0
   for i in range(0,len(rr),4):
    r=reject_loss(m,rr[i:i+4]);weighted+=float(r['row'])*r['row_count'];nr+=r['row_count']
    for k in ['known_negative','unknown','protected','known_flips','unknown_flips','flips','raw_flips']:total[k]+=r[k]
   if nr:macros.append(weighted/nr)
 assert macros and total['known_negative']>0 and total['protected']>0
 row=float(np.mean(macros));rate=total['flips']/total['protected'];eligible=total['known_flips']==0 and rate<=.01
 return dict(legacy_macroCE=v['legacy_macroCE'],new_row_macroCE=v['new_row_macroCE'],rival_column_macroCE=v['rival_column_macroCE'],reject_knownrow_macroCE=row,selection_objective=.4*v['legacy_macroCE']+.2*v['new_row_macroCE']+.2*v['rival_column_macroCE']+.2*row,**dict(total),flip_rate=rate,eligible=eligible)
def main(seed):
 p=rt.verify();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);lock=json.loads((c.OUT/'collection_lock.json').read_text());rejects={};groups={}
 for phase in ['train','selection']:
  assert c.sha(c.OUT/(phase+'_reject.pkl'))==lock[phase]
  target=json.loads((c.OUT/'seed_target_lock.json').read_text())[f'{seed}_{phase}'];assert c.sha(target['path'])==target['sha256']
  with open(target['path'],'rb') as h:rejects[phase]=pickle.load(h)
  with open(p['old_groups'][phase]['path'],'rb') as h:groups[phase]=pickle.load(h)
 rows=read(p['base_data']+p['V66_training']);data=pack(rows);vr=read(p['legacy_selection']);val=pack(vr);scenes=[r[3] for r in vr];cfg=p['training'];steps=(len(rows)+cfg['batch']-1)//cfg['batch'];start=next(r for r in p['start_models'] if r['seed']==seed)
 for arm in p['arms']:
  torch.manual_seed(seed);m,meta=load(start['path']);initial={k:v.clone() for k,v in m.state_dict().items()}
  for h in [m.motion,m.appearance,m.gate,m.no_match]:h.requires_grad_(True)
  params=[v for v in m.parameters() if v.requires_grad];opt=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=cfg['weight_decay']);m.eval();best=validate(m,val,scenes,groups['selection'],rejects['selection']);assert best['eligible'],'Epoch0 must satisfy rejection gate';state={k:v.clone() for k,v in initial.items()};best_epoch=0;history=[dict(epoch=0,train_loss=None,**best)];updates=0;grads={};used_old=set();used_rej=set();streams={key:torch.randperm(len(rr),generator=torch.Generator().manual_seed(seed+offset)).tolist() for key,rr,offset in [('old',groups['train'],12345),('reject',rejects['train'],54321)]}
  for epoch in range(1,cfg['epochs']+1):
   order=torch.randperm(len(rows),generator=torch.Generator().manual_seed(seed+10000*epoch));total=0.;m.train()
   for batch,ids in enumerate(order.split(cfg['batch'])):
    draw=((epoch-1)*steps+batch)*4;og=[streams['old'][(draw+j)%len(streams['old'])] for j in range(4)];rg=[streams['reject'][(draw+j)%len(streams['reject'])] for j in range(4)];used_old.update(og);used_rej.update(rg);pp,qq,y=[v[ids] for v in data];opt.zero_grad(set_to_none=True);dp,dq,dd=m(pp,qq,True);ce=loss_rows(torch.log(pp[...,0].clamp_min(1e-8)/.8)+dp,dq,y).mean();g=group_loss(m,[groups['train'][j] for j in og]);r=reject_loss(m,[rejects['train'][j] for j in rg]);loss=ce+.5*g['row']+.25*g['column']+.25*r['row']+.01*(dd['delta'][y>=0].square().mean()+g['anchor']+r['anchor'])
    if arm=='preserve_rejection':loss=loss+.5*r['preserve']
    assert torch.isfinite(loss);loss.backward()
    for name,h in [('motion',m.motion),('appearance',m.appearance),('gate',m.gate),('no_match',m.no_match)]:grads[name]=max(grads.get(name,0.),float(sum(v.grad.square().sum() for v in h.parameters()).sqrt()))
    assert all(v.grad is None for v in m.base.parameters());torch.nn.utils.clip_grad_norm_(params,5);opt.step();updates+=1;total+=float(loss.detach())
   m.eval();v=validate(m,val,scenes,groups['selection'],rejects['selection']);history.append(dict(epoch=epoch,train_loss=total/steps,**v))
   if v['eligible'] and v['selection_objective']<best['selection_objective']-1e-6:best=v;best_epoch=epoch;state={k:v.detach().clone() for k,v in m.state_dict().items()}
   print('TRAIN',seed,arm,epoch,'eligible',v['eligible'],'known flips',v['known_flips'],'all flips',round(100*v['flip_rate'],3),'selected',best_epoch,flush=True)
  assert all(v>0 for v in grads.values());assert all(torch.equal(v,initial[k]) for k,v in m.state_dict().items() if k.startswith('base.') or k.endswith(('_mean','_std')))
  folder=c.OUT/'models'/arm/f's{seed}';folder.mkdir(parents=True,exist_ok=True);c.write(folder/'epochs.csv',history);torch.save(dict(state_dict=state,scaler=meta['scaler'],adaptive=True,seed=seed,best_epoch=best_epoch,base_path=meta['base_path'],plan_sha256=c.sha(c.OUT/'plan.json'),collection_sha256=lock),folder/'best.pt');c.save(folder/'summary.json',dict(seed=seed,arm=arm,epochs=16,updates=updates,best_epoch=best_epoch,initial=history[0],best=best,gradient_max=grads,base_and_scalers_frozen=True,executed_weights_changed=any(not torch.equal(v,initial[k]) for k,v in m.state_dict().items()),selected_weights_changed=any(not torch.equal(v,initial[k]) for k,v in state.items()),legacy_training_rows=len(rows),old_groups=len(groups['train']),reject_groups=len(rejects['train']),old_groups_used=len(used_old),reject_groups_used=len(used_rej),sha256=c.sha(folder/'best.pt')));print('SELECTED',seed,arm,best_epoch,flush=True)
 rt.verify()
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
