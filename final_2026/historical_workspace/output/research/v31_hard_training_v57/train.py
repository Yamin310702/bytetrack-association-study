import common as c
import torch,numpy as np,json,argparse
from network import load,loss_rows
def read(entries):
 rows=[]
 for e in entries:
  with np.load(e['path']) as archive:z={k:archive[k] for k in ['pair','query','labels','offsets']}
  for i,(a,b) in enumerate(zip(z['offsets'][:-1],z['offsets'][1:])):rows.append((z['pair'][a:b].copy(),z['query'][i].copy(),z['labels'][a:b].copy(),e['scene']))
 return rows
def pack(rows):
 n=len(rows);k=max(len(r[2]) for r in rows);p=torch.zeros(n,k,18);q=torch.tensor(np.stack([r[1] for r in rows]));y=torch.full((n,k),-1,dtype=torch.long)
 for i,(pp,qq,yy,s) in enumerate(rows):p[i,:len(pp)]=torch.tensor(pp);y[i,:len(yy)]=torch.tensor(yy,dtype=torch.long)
 return p,q,y
def metrics(m,data,scenes):
 ls=[]
 with torch.no_grad():
  for start in range(0,len(data[1]),128):
   p,q,y=[x[start:start+128] for x in data];dp,dq=m(p,q);ls.extend(loss_rows(torch.log(p[...,0].clamp_min(1e-8)/.8)+dp,dq,y).double().tolist())
 a=np.array(ls);ss=np.array(scenes);pos=(data[2].numpy()==1).any(1)
 return dict(CE=float(a.mean()),scene_CE=float(np.mean([a[ss==s].mean() for s in sorted(set(scenes))])),positive_CE=float(a[pos].mean()),no_match_CE=float(a[~pos].mean()))
def main(seed):
 p=c.prepare();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);base=read(p['base_data']);hard=read([dict(path=str(c.OUT/'hard_train.npz'),scene='hard_training_only')]);assert len(base)==20192;selection=read(p['selection_data']);val=pack(selection);scenes=[r[3] for r in selection];data=pack(base+hard);n=len(base);h=len(hard);extra=min(n//10,4*h);mi=next(r for r in p['models'] if r['seed']==seed)
 for arm in p['arms']:
  torch.manual_seed(seed);m,meta=load(mi['path']);m.requires_grad_(True);initial={k:v.clone() for k,v in m.state_dict().items()};opt=torch.optim.AdamW(m.parameters(),lr=p['lr'],weight_decay=p['weight_decay']);best=metrics(m,val,scenes);state={k:v.clone() for k,v in initial.items()};best_epoch=0;history=[dict(epoch=0,train_CE='',**best)];updates=0;grads={};folder=c.OUT/'models'/arm/f's{seed}';folder.mkdir(parents=True,exist_ok=True)
  for epoch in range(1,p['epochs']+1):
   gen=torch.Generator().manual_seed(seed+10000*epoch);original=torch.randperm(n,generator=gen);control_extra=torch.randperm(n,generator=gen)[:extra];hard_extra=torch.cat([torch.randperm(h,generator=gen) for _ in range(4)])[:extra]+n;order=torch.cat([original,hard_extra if arm=='hard_replay' else control_extra]);assert len(order)==n+extra and torch.equal(order[:n].sort().values,torch.arange(n));mix=torch.randperm(len(order),generator=gen);order=order[mix];m.train();total=0
   for ids in order.split(p['batch']):
    pp,qq,y=[x[ids] for x in data];opt.zero_grad(set_to_none=True);dp,dq=m(pp,qq);loss=loss_rows(torch.log(pp[...,0].clamp_min(1e-8)/.8)+dp,dq,y).mean();assert torch.isfinite(loss);loss.backward()
    for name,layer in m.named_modules():
     if isinstance(layer,torch.nn.Linear):grads[name]=max(grads.get(name,0),float(sum(v.grad.square().sum() for v in layer.parameters()).sqrt()))
    torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();updates+=1;total+=float(loss.detach())*len(ids)
   m.eval();v=metrics(m,val,scenes);history.append(dict(epoch=epoch,train_CE=total/len(order),**v))
   if v['scene_CE']<best['scene_CE']-1e-6:best=v;state={k:x.detach().clone() for k,x in m.state_dict().items()};best_epoch=epoch
   if epoch%5==0:print('TRAIN',seed,arm,epoch,'best',best_epoch,'sceneCE',v['scene_CE'],flush=True)
  assert all(v>0 for v in grads.values());assert all(torch.equal(v,initial[k]) for k,v in state.items() if k.endswith(('_mean','_std')));executed_changed=any(not torch.equal(v,initial[k]) for k,v in m.state_dict().items());changed=any(not torch.equal(v,initial[k]) for k,v in state.items());c.write(folder/'epochs.csv',history);torch.save(dict(state_dict=state,scaler=meta['scaler'],seed=seed,arm=arm,best_epoch=best_epoch,plan_sha256=c.sha(c.OUT/'plan.json'),collection_sha256=c.sha(c.OUT/'collection.json')),folder/'best.pt');c.save(folder/'summary.json',dict(seed=seed,arm=arm,parameters=1330,base_queries=n,new_hard_queries=h,extra_draws_per_epoch=extra,all_original_each_epoch=True,epochs=p['epochs'],updates=updates,best_epoch=best_epoch,initial=history[0],best=best,executed_weights_changed=executed_changed,selected_weights_changed=changed,gradient_max=grads,sha256=c.sha(folder/'best.pt')));print('SELECTED',seed,arm,best_epoch,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
