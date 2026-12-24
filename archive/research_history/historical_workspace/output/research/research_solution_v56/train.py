import common as c
import torch,numpy as np,json,argparse,statistics
from network import load as rank_load,loss_rows
from model import Fusion
from solution_model import BoundedResidual

def read(entries):
 rows=[]
 for e in entries:
  with np.load(e['path']) as zz:z={k:zz[k] for k in zz.files}
  for i,(a,b) in enumerate(zip(z['offsets'][:-1],z['offsets'][1:])):rows.append((z['pair'][a:b].copy(),z['query'][i].copy(),z['labels'][a:b].copy(),e['scene']))
 return rows

def pack(rows):
 n=len(rows);k=max(len(r[2]) for r in rows);p=torch.zeros(n,k,18);q=torch.tensor(np.stack([r[1] for r in rows]));y=torch.full((n,k),-1,dtype=torch.long)
 for i,(pp,qq,yy,s) in enumerate(rows):p[i,:len(pp)]=torch.tensor(pp);y[i,:len(yy)]=torch.tensor(yy,dtype=torch.long)
 return p,q,y

def scores(m,arm,pp,qq):
 if arm=='bounded_residual':pair,no,delta=m(pp,qq,True);s=torch.log(pp[...,0].clamp_min(1e-8)/.8)+pair
 else:s,no=m(pp,qq);delta=None
 return s,no,delta

def metric(m,arm,data,scenes):
 losses=[]
 with torch.no_grad():
  for a in range(0,len(data[1]),128):
   pp,qq,y=[x[a:a+128] for x in data];s,no,_=scores(m,arm,pp,qq);losses.extend(loss_rows(s,no,y).double().tolist())
 losses=np.array(losses);ys=data[2].numpy();pos=(ys==1).any(1);ss=np.asarray(scenes);return dict(CE=float(losses.mean()),scene_CE=float(np.mean([losses[ss==s].mean() for s in sorted(set(scenes))])),positive_CE=float(losses[pos].mean()),no_match_CE=float(losses[~pos].mean()))

def main(seed):
 plan=c.prepare();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);datasets={key:read(plan[key]) for key in ['thin_data','restored_data']};selection=read(plan['selection_data']);val=pack(selection);scenes=[r[3] for r in selection];info=next(r for r in plan['models'] if r['seed']==seed);base,meta=rank_load(info['path']);scaler=meta['scaler'];initial_fusion=None
 for arm in plan['arms']:
  torch.manual_seed(seed)
  if arm=='bounded_residual':base,_=rank_load(info['path']);m=BoundedResidual(base,plan['residual_bound']);initial_base={k:v.clone() for k,v in base.state_dict().items()}
  else:m=Fusion(scaler,True)
  init={k:v.clone() for k,v in m.state_dict().items()}
  if arm=='thin_fusion':initial_fusion=init
  if arm=='restored_fusion':assert all(torch.equal(v,initial_fusion[k]) for k,v in init.items())
  rr=datasets['thin_data' if arm=='thin_fusion' else 'restored_data'];train=pack(rr);parameters=[p for p in m.parameters() if p.requires_grad];opt=torch.optim.AdamW(parameters,lr=plan['lr'],weight_decay=plan['weight_decay']);generator=torch.Generator().manual_seed(seed);best=metric(m,arm,val,scenes);best_epoch=0;state={k:v.clone() for k,v in init.items()};history=[dict(epoch=0,train_CE='',**best)];grads={};updates=0;folder=c.OUT/'models'/arm/f's{seed}';folder.mkdir(parents=True,exist_ok=True)
  for epoch in range(1,plan['epochs']+1):
   order=torch.cat([torch.randperm(len(rr),generator=generator) for _ in range((plan['epoch_draws']+len(rr)-1)//len(rr))])[:plan['epoch_draws']];total=0;m.train()
   for ids in order.split(plan['batch']):
    pp,qq,y=[x[ids] for x in train];opt.zero_grad(set_to_none=True);s,no,delta=scores(m,arm,pp,qq);loss=loss_rows(s,no,y).mean();penalty=plan['residual_penalty']*delta[y>=0].square().mean() if delta is not None else 0;objective=loss+penalty;assert torch.isfinite(objective);objective.backward()
    heads=[('correction',m.correction),('gate',m.gate)] if arm=='bounded_residual' else [('motion',m.motion),('appearance',m.appearance),('gate',m.gate),('no_match',m.no_match)]
    for name,h in heads:grads[name]=max(grads.get(name,0),float(sum(v.grad.square().sum() for v in h.parameters()).sqrt()))
    torch.nn.utils.clip_grad_norm_(parameters,5);opt.step();updates+=1;total+=float(loss.detach())*len(ids)
   m.eval();v=metric(m,arm,val,scenes);history.append(dict(epoch=epoch,train_CE=total/plan['epoch_draws'],**v))
   if v['scene_CE']<best['scene_CE']-1e-6:best=v;best_epoch=epoch;state={k:x.detach().clone() for k,x in m.state_dict().items()}
   if epoch%5==0:print('TRAIN',seed,arm,epoch,'sceneCE',round(v['scene_CE'],6),'best',best_epoch,flush=True)
  assert all(g>0 for g in grads.values());assert updates==4320
  if arm=='bounded_residual':assert all(torch.equal(v,initial_base[k]) for k,v in base.state_dict().items())
  c.write(folder/'epochs.csv',history);torch.save(dict(state_dict=state,scaler=scaler,arm=arm,bound=plan['residual_bound'],seed=seed,best_epoch=best_epoch,plan_sha256=c.sha(c.OUT/'plan.json')),folder/'best.pt');c.save(folder/'summary.json',dict(arm=arm,seed=seed,epochs=30,updates=updates,draws_per_epoch=18424,train_queries=len(rr),trainable_parameters=sum(p.numel() for p in parameters),best_epoch=best_epoch,initial_selection=history[0],best_selection=best,gradient_max=grads,selected_weights_changed=any(not torch.equal(v,init[k]) for k,v in state.items()),base_frozen=arm=='bounded_residual',sha256=c.sha(folder/'best.pt')));print('SELECTED',seed,arm,best_epoch,best,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
