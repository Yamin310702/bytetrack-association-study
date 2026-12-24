import common as c
import numpy as np,torch,json,argparse
from model import load
from network import loss_rows
from logic import orders

def read(path):
 with np.load(path) as z:
  return [(z['pair'][a:b].copy(),z['query'][i].copy(),z['labels'][a:b].copy(),z['meta'][i].copy()) for i,(a,b) in enumerate(zip(z['offsets'][:-1],z['offsets'][1:]))]
def pack(rr):
 n=len(rr);k=max(len(r[2]) for r in rr);pp=torch.zeros(n,k,18);qq=torch.tensor(np.stack([r[1] for r in rr]));yy=torch.full((n,k),-1,dtype=torch.long)
 for i,(p,q,y,meta) in enumerate(rr):pp[i,:len(p)]=torch.from_numpy(p);yy[i,:len(y)]=torch.tensor(y,dtype=torch.long)
 return pp,qq,yy

def metric(m,data):
 vals=[];has=[];good=[]
 with torch.no_grad():
  for a in range(0,len(data[1]),128):
   pp,qq,yy=[x[a:a+128] for x in data];s,no=m(pp,qq);vals.extend(loss_rows(s,no,yy).double().tolist());pos=(yy==1).any(1);has.extend(pos.tolist());idx=torch.cat([s.masked_fill(yy<0,-1e9),no[:,None]],1).argmax(1);sel=yy.gather(1,idx.clamp(max=yy.shape[1]-1)[:,None]).squeeze(1);good.extend((((idx==yy.shape[1])&~pos)|((idx<yy.shape[1])&(sel==1))).tolist())
 vals=np.asarray(vals);has=np.asarray(has);good=np.asarray(good);assert has.any() and (~has).any()
 return dict(CE=float(vals.mean()),positive_CE=float(vals[has].mean()),no_match_CE=float(vals[~has].mean()),balanced_CE=float(.5*vals[has].mean()+.5*vals[~has].mean()),accuracy=float(good.mean()),no_match_correct=int(good[~has].sum()),no_match_queries=int((~has).sum()),queries=len(has))

def main(seed):
 plan=c.prepare();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);old=[];vr=[]
 for e in plan['base_groups']:(old if e['phase']=='train' else vr).extend(read(e['path']))
 receipt=json.loads((c.OUT/'collection.json').read_text());assert c.sha(c.OUT/'hard_train.npz')==receipt['sha256'];hard=read(c.OUT/'hard_train.npz');train=pack(old+hard);val=pack(vr);n=len(old);h=len(hard);checkpoint=next(e for e in plan['models'] if e['seed']==seed);initials=[]
 for arm in plan['arms']:
  torch.manual_seed(seed);m,meta=load(checkpoint['path']);m.requires_grad_(True);initial={k:v.clone() for k,v in m.state_dict().items()};initials.append(initial);opt=torch.optim.AdamW(m.parameters(),lr=plan['lr'],weight_decay=plan['weight_decay']);best=metric(m,val);best_epoch=0;state={k:v.clone() for k,v in initial.items()};history=[dict(epoch=0,train_CE='',**best)];stale=0;grads={};steps=0;folder=c.OUT/'models'/arm/f's{seed}';folder.mkdir(parents=True,exist_ok=True)
  for epoch in range(1,plan['epochs']+1):
   control,experiment=orders(n,h,seed,epoch);order=control if arm=='old_control' else experiment;total=0;m.train()
   for ids in order.split(plan['batch']):
    pp,qq,yy=[x[ids] for x in train];opt.zero_grad(set_to_none=True);s,no=m(pp,qq);loss=loss_rows(s,no,yy).mean();assert torch.isfinite(loss);loss.backward()
    for name,head in [('motion',m.motion),('appearance',m.appearance),('gate',m.gate),('no_match',m.no_match)]:grads[name]=max(grads.get(name,0),float(sum(x.grad.square().sum() for x in head.parameters()).sqrt()))
    torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();steps+=1;total+=float(loss.detach())*len(ids)
   m.eval();v=metric(m,val);history.append(dict(epoch=epoch,train_CE=total/n,**v));c.write(folder/'epochs.csv',history)
   if v['balanced_CE']<best['balanced_CE']-1e-6:best=v;best_epoch=epoch;state={k:x.detach().clone() for k,x in m.state_dict().items()};stale=0
   else:stale+=1
   print('TRAIN',seed,arm,epoch,'balancedCE',round(v['balanced_CE'],5),'best',best_epoch,flush=True)
   # Same fixed ten-epoch update budget in both arms; criterion chooses checkpoint only.
  assert all(v>0 for v in grads.values());assert any(not torch.equal(v,initial[k]) for k,v in m.state_dict().items())
  for k in meta['scaler']:assert torch.equal(m.state_dict()[k],initial[k])
  torch.save(dict(state_dict=state,scaler=meta['scaler'],adaptive=True,seed=seed,best_epoch=best_epoch,plan_sha256=c.sha(c.OUT/'plan.json')),folder/'best.pt')
  c.save(folder/'summary.json',dict(seed=seed,arm=arm,epochs=epoch,steps=steps,draws_per_epoch=n,hard_draws_per_epoch=0 if arm=='old_control' else min(n//10,4*h),hard_pool=h,parameters=sum(x.numel() for x in m.parameters()),best_epoch=best_epoch,initial_validation=history[0],best_validation=best,optimizer_changed_weights=True,selected_weights_changed=any(not torch.equal(v,initial[k]) for k,v in state.items()),scaler_fixed=True,gradient_max=grads,sha256=c.sha(folder/'best.pt')))
 assert all(torch.equal(initials[0][k],initials[1][k]) for k in initials[0]);print('PAIRED TRAINING COMPLETE',seed,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
