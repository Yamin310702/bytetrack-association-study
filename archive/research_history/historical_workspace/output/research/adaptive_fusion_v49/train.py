import common as c
import numpy as np,torch,json,argparse,statistics
from model import Fusion
from network import loss_rows

def rows(phase):
 out=[]
 for e in json.loads((c.OUT/'inventory.json').read_text()):
  if e['phase']!=phase:continue
  assert c.sha(e['path'])==e['sha256'];z=np.load(e['path'])
  for i in range(len(z['query'])):
   a,b=z['offsets'][i:i+2];out.append((z['pair'][a:b].copy(),z['query'][i].copy(),z['labels'][a:b].copy(),z['meta'][i].copy()))
 return out

def pack(rr):
 n=len(rr);k=max(len(r[2]) for r in rr);p=torch.zeros(n,k,18);q=torch.tensor(np.stack([r[1] for r in rr]));y=torch.full((n,k),-1,dtype=torch.long)
 for i,(a,b,yy,meta) in enumerate(rr):p[i,:len(a)]=torch.from_numpy(a);y[i,:len(a)]=torch.from_numpy(yy.astype(np.int64))
 return p,q,y

def metric(m,ds):
 loss=correct=0;alphas=[]
 with torch.no_grad():
  for a in range(0,len(ds[1]),128):
   p,q,y=[x[a:a+128] for x in ds];score,no,alpha,_,_=m(p,q,True);loss+=float(loss_rows(score,no,y).sum());idx=torch.cat([score.masked_fill(y<0,-1e9),no[:,None]],1).argmax(1);has=(y==1).any(1);sel=y.gather(1,idx.clamp(max=y.shape[1]-1)[:,None]).squeeze(1);correct+=int((((idx==y.shape[1])&~has)|((idx<y.shape[1])&(sel==1))).sum());alphas.extend(alpha[y>=0].tolist())
 return dict(CE=loss/len(ds[1]),accuracy=correct/len(ds[1]),queries=len(ds[1]),mean_alpha=sum(alphas)/len(alphas))

def main(seed):
 plan=c.prepare();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);tr=rows('train');vr=rows('validation');train=pack(tr);val=pack(vr)
 pairs=torch.tensor(np.concatenate([r[0][r[2]>=0] for r in tr]));queries=train[1];scaler={}
 for name,x in [('pair',pairs),('query',queries)]:scaler[name+'_mean']=x.double().mean(0).float().tolist();scaler[name+'_std']=x.double().std(0,unbiased=False).clamp_min(.05).float().tolist()
 c.save(c.OUT/'scaler.json',scaler)
 for arm in plan['arms']:
  torch.manual_seed(seed);m=Fusion(scaler,arm=='adaptive');initial={k:v.clone() for k,v in m.state_dict().items()};opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=plan['lr'],weight_decay=plan['weight_decay']);gen=torch.Generator().manual_seed(seed);best=metric(m,val);best_epoch=0;state={k:v.clone() for k,v in initial.items()};history=[dict(epoch=0,train_CE=metric(m,train)['CE'],**best)];stale=0;grads={};steps=0
  folder=c.OUT/'models'/arm/f's{seed}';folder.mkdir(parents=True,exist_ok=True)
  for epoch in range(1,plan['epochs']+1):
   m.train();order=torch.randperm(len(train[1]),generator=gen);total=0
   for ids in order.split(plan['batch']):
    p,q,y=[x[ids] for x in train];opt.zero_grad(set_to_none=True);score,no=m(p,q);loss=loss_rows(score,no,y).mean();assert torch.isfinite(loss);loss.backward()
    for name,h in [('motion',m.motion),('appearance',m.appearance),('gate',m.gate),('no_match',m.no_match)]:
     gs=[v.grad.square().sum() for v in h.parameters() if v.grad is not None]
     if gs:grads[name]=max(grads.get(name,0),float(sum(gs).sqrt()))
    torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();steps+=1;total+=float(loss.detach())*len(ids)
   m.eval();v=metric(m,val);history.append(dict(epoch=epoch,train_CE=total/len(train[1]),**v));c.write(folder/'epochs.csv',history)
   if v['CE']<best['CE']-1e-6:best=v;best_epoch=epoch;state={k:v.detach().clone() for k,v in m.state_dict().items()};stale=0
   else:stale+=1
   print('TRAIN',seed,arm,epoch,'CE',round(v['CE'],5),'best',best_epoch,flush=True)
   if stale>=plan['patience']:break
  assert all(grads[k]>0 for k in ['motion','appearance','no_match']+(['gate'] if arm=='adaptive' else []));assert any(not torch.equal(t,initial[k]) for k,t in m.state_dict().items())
  summary=dict(seed=seed,arm=arm,parameters=sum(v.numel() for v in m.parameters()),trainable_parameters=sum(v.numel() for v in m.parameters() if v.requires_grad),train_queries=len(tr),validation_queries=len(vr),epochs_run=epoch,steps=steps,best_epoch=best_epoch,initial_validation=history[0],best_validation=best,gradient_max=grads,selected_weights_changed=any(not torch.equal(t,initial[k]) for k,t in state.items()),optimizer_changed_weights=True,scaler_train_only=True)
  torch.save(dict(state_dict=state,scaler=scaler,adaptive=arm=='adaptive',seed=seed,best_epoch=best_epoch,plan_sha256=c.sha(c.OUT/'plan.json')),folder/'best.pt');summary['sha256']=c.sha(folder/'best.pt');c.save(folder/'summary.json',summary)
  m.load_state_dict(state);m.eval();alpha_rows=[]
  with torch.no_grad():
   for a in range(0,len(vr),128):
    pp,qq,yy=[x[a:a+128] for x in val];_,_,alpha,_,_=m(pp,qq,True)
    for i in range(len(pp)):
     y=yy[i];meta=vr[a+i][3]
     for j in torch.nonzero(y>=0).flatten().tolist():alpha_rows.append(dict(seed=seed,arm=arm,missing_frames=int(meta[3]),label=int(y[j]),alpha=float(alpha[i,j])))
  c.write(folder/'validation_alpha.csv',alpha_rows);print('SELECTED',seed,arm,best_epoch,best,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
