import common as c
import torch,numpy as np,argparse,json
from network import load,loss_rows
def read(entries):
 rows=[]
 for e in entries:
  if not e.get('path'):continue
  with np.load(e['path']) as zz:z={k:zz[k] for k in ['pair','query','labels','offsets']}
  for i,(a,b) in enumerate(zip(z['offsets'][:-1],z['offsets'][1:])):rows.append((z['pair'][a:b].copy(),z['query'][i].copy(),z['labels'][a:b].copy(),e['scene']))
 return rows
def pack(rows):
 n=len(rows);k=max(len(x[2]) for x in rows);p=torch.zeros(n,k,18);q=torch.tensor(np.stack([x[1] for x in rows]));y=torch.full((n,k),-1,dtype=torch.long)
 for i,(pp,qq,yy,scene) in enumerate(rows):p[i,:len(pp)]=torch.tensor(pp);y[i,:len(yy)]=torch.tensor(yy,dtype=torch.long)
 return p,q,y
def metrics(m,data,scenes):
 loss=[]
 with torch.no_grad():
  for start in range(0,len(scenes),128):
   p,q,y=[v[start:start+128] for v in data];dp,dq=m(p,q);loss.extend(loss_rows(torch.log(p[...,0].clamp_min(1e-8)/.8)+dp,dq,y).double().tolist())
 a=np.array(loss);ss=np.array(scenes);return dict(CE=float(a.mean()),macroCE=float(np.mean([a[ss==s].mean() for s in sorted(set(scenes))])))
def main(seed):
 p=c.prepare();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);inventory=json.loads((c.OUT/'inventory.json').read_text());hard=read([x for x in inventory if x['phase']=='train']);base=read(p['base_data']);assert len(base)==20192
 valbase=read(p['base_selection']);valnew=read([x for x in inventory if x['phase']=='selection']);vb=pack(valbase);vn=pack(valnew);data=pack(base+hard);n=len(base);h=len(hard);extra=min(p['training']['extra_cap'],p['training']['extra_repeats']*h);mi=next(x for x in p['rank_models'] if x['seed']==seed)
 def val(m):
  b=metrics(m,vb,[r[3] for r in valbase]);a=metrics(m,vn,[r[3] for r in valnew]);return dict(base_CE=b['CE'],base_macroCE=b['macroCE'],relink_CE=a['CE'],relink_macroCE=a['macroCE'],selection_objective=.5*(b['macroCE']+a['macroCE']))
 for arm in ['replay_head','learned_relink']:
  torch.manual_seed(seed);m,meta=load(mi['path']);m.requires_grad_(True);initial={k:v.clone() for k,v in m.state_dict().items()};opt=torch.optim.AdamW(m.parameters(),lr=p['training']['lr'],weight_decay=p['training']['weight_decay']);best=val(m);state={k:v.clone() for k,v in initial.items()};best_epoch=0;history=[dict(epoch=0,train_CE=None,**best)];updates=0;grads={};folder=c.OUT/'models'/arm/f's{seed}';folder.mkdir(parents=True,exist_ok=True)
  for epoch in range(1,p['training']['epochs']+1):
   gen=torch.Generator().manual_seed(seed+10000*epoch);original=torch.randperm(n,generator=gen);control_extra=torch.randperm(n,generator=gen)[:extra];hard_extra=torch.cat([torch.randperm(h,generator=gen) for _ in range(p['training']['extra_repeats'])])[:extra]+n;order=torch.cat([original,hard_extra if arm=='learned_relink' else control_extra]);assert torch.equal(order[:n].sort().values,torch.arange(n));order=order[torch.randperm(len(order),generator=gen)];m.train();total=0.
   for ids in order.split(p['training']['batch']):
    pp,qq,y=[x[ids] for x in data];opt.zero_grad(set_to_none=True);dp,dq=m(pp,qq);loss=loss_rows(torch.log(pp[...,0].clamp_min(1e-8)/.8)+dp,dq,y).mean();assert torch.isfinite(loss);loss.backward()
    for name,layer in m.named_modules():
     if isinstance(layer,torch.nn.Linear):grads[name]=max(grads.get(name,0.),float(sum(v.grad.square().sum() for v in layer.parameters()).sqrt()))
    torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();updates+=1;total+=float(loss.detach())*len(ids)
   m.eval();v=val(m);history.append(dict(epoch=epoch,train_CE=total/len(order),**v))
   if v['selection_objective']<best['selection_objective']-1e-6:best=v;state={k:x.detach().clone() for k,x in m.state_dict().items()};best_epoch=epoch
   print('TRAIN',seed,arm,epoch,'best',best_epoch,'objective',v['selection_objective'],flush=True)
  assert all(v>0 for v in grads.values());assert all(torch.equal(v,initial[k]) for k,v in state.items() if k.endswith(('_mean','_std')));c.write(folder/'epochs.csv',history);torch.save(dict(state_dict=state,scaler=meta['scaler'],seed=seed,arm=arm,best_epoch=best_epoch,plan_sha256=c.sha(c.OUT/'plan.json'),inventory_sha256=c.sha(c.OUT/'inventory.json')),folder/'best.pt');c.save(folder/'summary.json',dict(seed=seed,arm=arm,parameters=1330,base_queries=n,new_queries=h,extra_draws_per_epoch=extra,all_original_each_epoch=True,epochs=p['training']['epochs'],updates=updates,best_epoch=best_epoch,initial=history[0],best=best,gradient_max=grads,executed_weights_changed=any(not torch.equal(v,initial[k]) for k,v in m.state_dict().items()),selected_weights_changed=any(not torch.equal(v,initial[k]) for k,v in state.items()),sha256=c.sha(folder/'best.pt')))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
