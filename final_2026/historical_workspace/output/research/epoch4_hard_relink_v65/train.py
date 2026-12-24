import common as c
import torch,numpy as np,argparse,json
helper=c.module('v65_training_math',c.V64/'train.py');read,pack,metrics=helper.read,helper.pack,helper.metrics
from network import load,loss_rows
def sample_extras(n,ns,nh,extra,repeats,gen):
 control=torch.randperm(n,generator=gen)[:extra]
 orders=[torch.randperm(nh,generator=gen) for _ in range(repeats)]
 strict=torch.cat([order[order<ns] for order in orders])[:extra]+n
 hard=torch.cat(orders)[:extra]+n
 return control,strict,hard
def main(seed):
 p=c.prepare();c.lock_code('training',['train.py','test_training.py']);torch.set_num_threads(1);torch.use_deterministic_algorithms(True);inv=json.loads((c.OUT/'inventory.json').read_text());base=read(p['base_data']);strict=read([r for r in inv if r['dataset']=='strict']);extra_hard=read([r for r in inv if r['dataset']=='hard_extra']);assert len(base)==20192 and strict;hard=strict+extra_hard;vbrows=read(p['base_selection']);vnrows=read([r for r in inv if r['dataset']=='selection']);vb=pack(vbrows);vn=pack(vnrows);data=pack(base+hard);n=len(base);ns=len(strict);nh=len(hard);extra=min(p['training']['extra_cap'],p['training']['max_repeats']*ns);mi=next(r for r in p['rank_models'] if r['seed']==seed)
 def val(m):
  a=metrics(m,vb,[r[3] for r in vbrows]);b=metrics(m,vn,[r[3] for r in vnrows]);return dict(base_CE=a['CE'],base_macroCE=a['macroCE'],relink_CE=b['CE'],relink_macroCE=b['macroCE'],selection_objective=.5*(a['macroCE']+b['macroCE']))
 for arm in ['replay_head','e4_strict','e4_hard']:
  torch.manual_seed(seed);m,meta=load(mi['path']);m.requires_grad_(True);initial={k:v.clone() for k,v in m.state_dict().items()};opt=torch.optim.AdamW(m.parameters(),lr=p['training']['lr'],weight_decay=p['training']['weight_decay']);best=val(m);state={k:v.clone() for k,v in initial.items()};best_epoch=0;hist=[dict(epoch=0,train_CE=None,**best)];updates=0;grads={};folder=c.OUT/'models'/arm/f's{seed}';folder.mkdir(parents=True,exist_ok=True)
  for epoch in range(1,p['training']['epochs']+1):
   gen=torch.Generator().manual_seed(seed+10000*epoch);original=torch.randperm(n,generator=gen);control_extra,strict_extra,hard_extra=sample_extras(n,ns,nh,extra,p['training']['max_repeats'],gen);tail=control_extra if arm=='replay_head' else strict_extra if arm=='e4_strict' else hard_extra;order=torch.cat([original,tail]);assert len(order)==n+extra and torch.equal(order[:n].sort().values,torch.arange(n));order=order[torch.randperm(len(order),generator=gen)];m.train();total=0
   for ids in order.split(p['training']['batch']):
    pp,qq,y=[v[ids] for v in data];opt.zero_grad(set_to_none=True);dp,dq=m(pp,qq);loss=loss_rows(torch.log(pp[...,0].clamp_min(1e-8)/.8)+dp,dq,y).mean();assert torch.isfinite(loss);loss.backward()
    for name,layer in m.named_modules():
     if isinstance(layer,torch.nn.Linear):grads[name]=max(grads.get(name,0.),float(sum(x.grad.square().sum() for x in layer.parameters()).sqrt()))
    torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();updates+=1;total+=float(loss.detach())*len(ids)
   m.eval();v=val(m);hist.append(dict(epoch=epoch,train_CE=total/len(order),**v))
   if v['selection_objective']<best['selection_objective']-1e-6:best=v;state={k:x.detach().clone() for k,x in m.state_dict().items()};best_epoch=epoch
   print('TRAIN',seed,arm,epoch,'selected',best_epoch,'objective',v['selection_objective'],flush=True)
  assert all(v>0 for v in grads.values());assert all(torch.equal(v,initial[k]) for k,v in state.items() if k.endswith(('_mean','_std')));c.write(folder/'epochs.csv',hist);torch.save(dict(state_dict=state,scaler=meta['scaler'],seed=seed,arm=arm,best_epoch=best_epoch,plan_sha256=c.sha(c.OUT/'plan.json'),inventory_sha256=c.sha(c.OUT/'inventory.json')),folder/'best.pt');c.save(folder/'summary.json',dict(seed=seed,arm=arm,parameters=1330,base_queries=n,strict_queries=ns,hard_extra_queries=len(extra_hard),hard_pool_queries=nh,extra_draws_per_epoch=extra,all_original_each_epoch=True,epochs=p['training']['epochs'],updates=updates,best_epoch=best_epoch,initial=hist[0],best=best,gradient_max=grads,executed_weights_changed=any(not torch.equal(v,initial[k]) for k,v in m.state_dict().items()),selected_weights_changed=any(not torch.equal(v,initial[k]) for k,v in state.items()),sha256=c.sha(folder/'best.pt')))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
