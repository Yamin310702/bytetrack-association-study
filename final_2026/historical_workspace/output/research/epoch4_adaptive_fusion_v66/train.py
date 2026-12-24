import common as c
import numpy as np,torch,json,argparse
from fusion import Fusion
from network import load as load_base,loss_rows
helper=c.module('v66_pack_helpers',c.ROOT/'learned_relink_v64/train.py');read,pack=helper.read,helper.pack
def metric(m,data,scenes):
 values=[]
 with torch.no_grad():
  for a in range(0,len(scenes),128):
   p,q,y=[x[a:a+128] for x in data];dp,dq=m(p,q);values.extend(loss_rows(torch.log(p[...,0].clamp_min(1e-8)/.8)+dp,dq,y).double().tolist())
 x=np.array(values);sc=np.array(scenes);hard=(data[2].numpy()==0).any(1);allmean=np.mean([x[sc==s].mean() for s in sorted(set(scenes))]);hardmean=np.mean([x[(sc==s)&hard].mean() for s in sorted(set(scenes)) if ((sc==s)&hard).any()]);assert hard.any()
 return dict(CE=float(x.mean()),all_macroCE=float(allmean),hard_macroCE=float(hardmean),selection_objective=float(.5*(allmean+hardmean)),queries=len(x),hard_queries=int(hard.sum()))
def main(seed):
 p=c.prepare();c.lock_code('training',['train.py']);torch.set_num_threads(1);torch.use_deterministic_algorithms(True);inventory=json.loads((c.OUT/'inventory.json').read_text());original=read(p['base_data']);assert len(original)==20192;new=read([e for e in inventory if e['phase']=='train']);selection=read([e for e in inventory if e['phase']=='selection']);train=original+new;data=pack(train);val=pack(selection);scenes=[r[3] for r in selection];hard=torch.tensor([len(original)+i for i,r in enumerate(new) if (r[2]==0).any()],dtype=torch.long);assert len(hard);extra=min(int(p['training']['extra_fraction']*len(train)),p['training']['hard_repeats']*len(hard));pairs=torch.tensor(np.concatenate([r[0][r[2]>=0] for r in train]));queries=data[1];scaler={}
 for name,x in [('pair',pairs),('query',queries)]:scaler[name+'_mean']=x.double().mean(0).float().tolist();scaler[name+'_std']=x.double().std(0,unbiased=False).clamp_min(.05).float().tolist()
 c.save(c.OUT/'scaler.json',scaler);basepath=next(r['path'] for r in p['rank_models'] if r['seed']==seed)
 for arm in ['fixed','adaptive']:
  torch.manual_seed(seed);base,metadata=load_base(basepath);m=Fusion(base,scaler,arm=='adaptive');initialbase={k:v.clone() for k,v in base.state_dict().items()};initial={k:v.clone() for k,v in m.state_dict().items()};opt=torch.optim.AdamW([v for v in m.parameters() if v.requires_grad],lr=p['training']['lr'],weight_decay=p['training']['weight_decay']);m.eval();best=metric(m,val,scenes);best_epoch=0;state={k:v.clone() for k,v in initial.items()};history=[dict(epoch=0,train_loss=None,**best)];grads={};updates=0;folder=c.OUT/'models'/arm/f's{seed}';folder.mkdir(parents=True,exist_ok=True)
  for epoch in range(1,p['training']['epochs']+1):
   gen=torch.Generator().manual_seed(seed+epoch*10000);original_order=torch.randperm(len(train),generator=gen);additional=torch.cat([hard[torch.randperm(len(hard),generator=gen)] for _ in range(p['training']['hard_repeats'])])[:extra];order=torch.cat([original_order,additional]);assert torch.equal(order[:len(train)].sort().values,torch.arange(len(train)));order=order[torch.randperm(len(order),generator=gen)];total=0.;m.train()
   for ids in order.split(p['training']['batch']):
    pp,qq,y=[x[ids] for x in data];opt.zero_grad(set_to_none=True);dp,dq,details=m(pp,qq,True);ce=loss_rows(torch.log(pp[...,0].clamp_min(1e-8)/.8)+dp,dq,y).mean();penalty=details['delta'][y>=0].square().mean();loss=ce+p['training']['anchor_penalty']*penalty;assert torch.isfinite(loss);loss.backward()
    for name,head in [('motion',m.motion),('appearance',m.appearance),('gate',m.gate),('no_match',m.no_match)]:
     gg=[v.grad.square().sum() for v in head.parameters() if v.grad is not None]
     if gg:grads[name]=max(grads.get(name,0.),float(sum(gg).sqrt()))
    assert all(v.grad is None for v in m.base.parameters());torch.nn.utils.clip_grad_norm_([v for v in m.parameters() if v.requires_grad],5);opt.step();updates+=1;total+=float(loss.detach())*len(ids)
   m.eval();v=metric(m,val,scenes);history.append(dict(epoch=epoch,train_loss=total/len(order),**v))
   if v['selection_objective']<best['selection_objective']-1e-6:best=v;best_epoch=epoch;state={k:x.detach().clone() for k,x in m.state_dict().items()}
   if epoch%4==0:print('TRAIN',seed,arm,epoch,'selected',best_epoch,'objective',v['selection_objective'],flush=True)
  assert all(grads.get(k,0)>0 for k in ['motion','appearance','no_match']+(['gate'] if arm=='adaptive' else []));assert all(torch.equal(v,initialbase[k]) for k,v in m.base.state_dict().items());c.write(folder/'epochs.csv',history);torch.save(dict(state_dict=state,scaler=scaler,adaptive=arm=='adaptive',seed=seed,best_epoch=best_epoch,base_path=basepath,plan_sha256=c.sha(c.OUT/'plan.json'),inventory_sha256=c.sha(c.OUT/'inventory.json')),folder/'best.pt');summary=dict(seed=seed,arm=arm,old_queries=len(original),new_queries=len(new),total_queries=len(train),new_hard_queries=len(hard),extra_draws=extra,all_training_queries_once_each_epoch=True,updates=updates,epochs=p['training']['epochs'],best_epoch=best_epoch,initial=history[0],best=best,head_parameters=sum(v.numel() for k,v in m.named_parameters() if not k.startswith('base.')),head_trainable=sum(v.numel() for v in m.parameters() if v.requires_grad),gradient_max=grads,base_unchanged=True,executed_weights_changed=any(not torch.equal(v,initial[k]) for k,v in m.state_dict().items()),selected_weights_changed=any(not torch.equal(v,initial[k]) for k,v in state.items()),sha256=c.sha(folder/'best.pt'));c.save(folder/'summary.json',summary);print('SELECTED',seed,arm,best_epoch,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
