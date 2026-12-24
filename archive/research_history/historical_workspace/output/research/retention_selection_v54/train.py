import common as c
import torch,numpy as np,json,argparse
from network import loss_rows
from joint_model import initialize
# Pure tensor/data helpers and exact paired sampler from pinned V53 source.
helpers=c.module('v54_v53_helpers',c.V53/'train.py')
read,pack,batches,metric=helpers.read,helpers.pack,helpers.batches,helpers.metric

def main(seed):
 p=c.prepare();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);tr=[];selection=[]
 for e in p['base_groups']:
  if e['phase']=='train':tr.extend(read(e['path']))
 tr.extend(read(p['hard_data']))
 for e in json.loads((c.OUT/'inventory.json').read_text()):assert c.sha(e['path'])==e['sha256'];selection.extend(read(e['path']))
 ds=pack(tr);val=pack(selection);orders=batches(ds[2],seed,p['steps']);info=next(m for m in p['models'] if m['seed']==seed);m,_=initialize(info['path'],True);initial={k:v.clone() for k,v in m.state_dict().items()};base_initial={k:v.clone() for k,v in m.base.state_dict().items()};opt=torch.optim.Adam([dict(params=[m.log_temperature,m.bias],lr=p['calibration_lr']),dict(params=list(m.base.parameters()),lr=p['head_lr'])]);first=metric(m,val);best={arm:first.copy() for arm in p['arms']};beststeps={arm:0 for arm in p['arms']};states={arm:{k:v.clone() for k,v in initial.items()} for arm in p['arms']};history=[dict(step=0,train_CE='',retention_eligible=True,**first)];reference=torch.load(c.V53/'results/models/joint_heads'/f's{seed}'/'best.pt',map_location='cpu',weights_only=False);exact_path=False;grads={}
 for step,ids in enumerate(orders,1):
  m.train();pp,qq,y=[x[ids] for x in ds];opt.zero_grad(set_to_none=True);s,no=m(pp,qq);loss=loss_rows(s,no,y).mean();penalty=p['calibration_identity_regularizer']*(m.log_temperature.square().mean()+m.bias.square())+p['head_anchor_regularizer']*sum((v-base_initial[k]).square().sum() for k,v in m.base.named_parameters())/596;objective=loss+penalty;assert torch.isfinite(objective);objective.backward()
  for name,head in [('motion',m.base.motion),('appearance',m.base.appearance),('gate',m.base.gate),('no_match',m.base.no_match)]:grads[name]=max(grads.get(name,0),float(sum(v.grad.square().sum() for v in head.parameters()).sqrt()))
  torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();m.project()
  if step==reference['best_step']:
   assert all(torch.equal(v,reference['state_dict'][k]) for k,v in m.state_dict().items()),'Training trajectory changed';exact_path=True
  if step%10==0:
   m.eval();v=metric(m,val);eligible=v['positive_CE']<=first['positive_CE']+1e-6;history.append(dict(step=step,train_CE=float(loss.detach()),retention_eligible=eligible,**v))
   for arm in p['arms']:
    if (arm=='unconstrained' or eligible) and v['macro_CE']<best[arm]['macro_CE']-1e-6:best[arm]=v;beststeps[arm]=step;states[arm]={k:x.detach().clone() for k,x in m.state_dict().items()}
 assert exact_path and all(g>0 for g in grads.values());c.write(c.OUT/'training'/f's{seed}_steps.csv',history);scaler={k:base_initial[k].tolist() for k in ['pair_mean','pair_std','query_mean','query_std']}
 for arm in p['arms']:
  folder=c.OUT/'models'/arm/f's{seed}';folder.mkdir(parents=True,exist_ok=True);torch.save(dict(state_dict=states[arm],scaler=scaler,arm=arm,seed=seed,best_step=beststeps[arm],plan_sha256=c.sha(c.OUT/'plan.json')),folder/'best.pt');c.save(folder/'summary.json',dict(seed=seed,arm=arm,training_steps=200,train_queries=len(tr),selection_queries=len(selection),train_path_matches_V53=True,best_step=beststeps[arm],initial_selection=first,best_selection=best[arm],retention_constraint_pass=best[arm]['positive_CE']<=first['positive_CE']+1e-6,gradient_max=grads,selected_weights_changed=beststeps[arm]>0,sha256=c.sha(folder/'best.pt')));print('SELECTED',seed,arm,beststeps[arm],best[arm],flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
