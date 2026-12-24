import common as c
import torch,numpy as np,argparse,json
from network import loss_rows
from model import load as base_load
from calibration import Calibrated

def read(path):
 with np.load(path) as zz:z={k:zz[k] for k in zz.files}
 return [(z['pair'][a:b],z['query'][i],z['labels'][a:b],z['meta'][i]) for i,(a,b) in enumerate(zip(z['offsets'][:-1],z['offsets'][1:]))]
def pack(rows):
 k=max(len(r[2]) for r in rows);p=torch.zeros(len(rows),k,18);q=torch.tensor(np.stack([r[1] for r in rows]));y=torch.full((len(rows),k),-1,dtype=torch.long)
 for i,(pp,qq,yy,meta) in enumerate(rows):p[i,:len(pp)]=torch.from_numpy(pp);y[i,:len(yy)]=torch.tensor(yy,dtype=torch.long)
 return p,q,y

def cache(base,ds):
 mm=[];aa=[];ww=[];nn=[]
 with torch.no_grad():
  for i in range(0,len(ds[1]),128):
   _,n,alpha,m,a=base(ds[0][i:i+128],ds[1][i:i+128],True);mm.append(m);aa.append(a);ww.append(alpha);nn.append(n)
 return torch.cat(mm),torch.cat(aa),torch.cat(ww),torch.cat(nn),ds[2]

def metrics(model,data):
 m,a,alpha,no,y=data;s=model.combine(m,a,alpha);loss=loss_rows(s,no,y);positive=(y==1).any(1);assert positive.any() and (~positive).any();pos=loss[positive].mean();neg=loss[~positive].mean();macro=.5*(pos+neg)
 return macro,dict(CE=float(loss.detach().mean()),positive_CE=float(pos.detach()),no_match_CE=float(neg.detach()),macro_CE=float(macro.detach()),positive_queries=int(positive.sum()),no_match_queries=int((~positive).sum()),**model.values())

def main(seed):
 plan=c.prepare();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);tr=[];va=[]
 for e in plan['base_groups']:(tr if e['phase']=='train' else va).extend(read(e['path']))
 tr.extend(read(plan['hard_data']));train=pack(tr);val=pack(va);info=next(e for e in plan['models'] if e['seed']==seed);base,_=base_load(info['path']);initial={k:v.clone() for k,v in base.state_dict().items()};traincache=cache(base,train);valcache=cache(base,val)
 for arm in plan['arms']:
  m=Calibrated(base,arm);params=[p for p in m.parameters() if p.requires_grad];assert sum(p.numel() for p in params)==(2 if arm=='shared' else 3);opt=torch.optim.Adam(params,lr=plan['lr']);_,best=metrics(m,valcache);initial_val=best.copy();best_step=0;state=(m.log_temperature.detach().clone(),m.bias.detach().clone());history=[dict(step=0,train_macro_CE='',**best)];maxgrads={};folder=c.OUT/'models'/arm/f's{seed}';folder.mkdir(parents=True,exist_ok=True)
  for step in range(1,plan['steps']+1):
   opt.zero_grad(set_to_none=True);loss,trainstats=metrics(m,traincache);penalty=plan['regularizer']*(m.log_temperature.square().mean()+m.bias.square());objective=loss+penalty;assert torch.isfinite(objective);objective.backward()
   for name,param in [('log_temperature',m.log_temperature),('bias',m.bias)]:maxgrads[name]=max(maxgrads.get(name,0),float(param.grad.norm()))
   opt.step();m.project()
   with torch.no_grad():_,v=metrics(m,valcache)
   history.append(dict(step=step,train_macro_CE=trainstats['macro_CE'],**v))
   if v['macro_CE']<best['macro_CE']-1e-6:best=v;best_step=step;state=(m.log_temperature.detach().clone(),m.bias.detach().clone())
  assert all(v>0 for v in maxgrads.values());assert all(torch.equal(v,initial[k]) for k,v in base.state_dict().items());assert all(v.grad is None for v in base.parameters());c.write(folder/'steps.csv',history);m.log_temperature.data.copy_(state[0]);m.bias.data.copy_(state[1]);torch.save(dict(base_path=info['path'],base_sha256=info['sha256'],arm=arm,seed=seed,best_step=best_step,log_temperature=state[0],bias=state[1],plan_sha256=c.sha(c.OUT/'plan.json')),folder/'best.pt');c.save(folder/'summary.json',dict(arm=arm,seed=seed,steps=plan['steps'],trainable_parameters=sum(p.numel() for p in params),base_head_parameters=596,base_weights_unchanged=True,base_gradients_none=True,initial_validation=initial_val,best_validation=best,best_step=best_step,gradient_max=maxgrads,train_queries=len(tr),validation_queries=len(va),selected_parameters_changed=best_step>0,checkpoint_sha256=c.sha(folder/'best.pt')));print('TRAINED',seed,arm,'step',best_step,best,flush=True)
 print('CALIBRATION TRAIN COMPLETE',seed,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
