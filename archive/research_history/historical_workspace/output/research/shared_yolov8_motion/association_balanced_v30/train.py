import config as s
from network import RankMLP,loss_rows
import torch,json,numpy as np,time,argparse,hashlib

def dataset(phase):
 groups=[]
 for r in json.loads((s.OUT/'group_inventory.json').read_text()):
  if r['phase']!=phase:continue
  p=s.OUT/r['path'];assert s.digest(p)==r['sha256'];loaded=np.load(p);z={k:loaded[k] for k in loaded.files};loaded.close()
  for i in range(len(z['query'])):
   lo,hi=z['offsets'][i:i+2];groups.append((torch.from_numpy(z['pair'][lo:hi].copy()),torch.from_numpy(z['query'][i].copy()),torch.from_numpy(z['prior'][lo:hi].copy()),torch.from_numpy(z['labels'][lo:hi].copy())))
 return groups

def batch(data,indices):
 if isinstance(data,tuple):
  ii=indices.long() if isinstance(indices,torch.Tensor) else torch.tensor(list(indices),dtype=torch.long)
  return tuple(a[ii] for a in data)
 rows=[data[int(i)] for i in indices];n=len(rows);k=max(len(r[2]) for r in rows);p=torch.zeros(n,k,18);q=torch.stack([r[1] for r in rows]);prior=torch.zeros(n,k);labels=torch.full((n,k),-1,dtype=torch.int64)
 for i,(pp,qq,ss,ll) in enumerate(rows):p[i,:len(ss)]=pp;prior[i,:len(ss)]=ss;labels[i,:len(ss)]=ll.long()
 return p,q,prior,labels

def category_weights(labels):
    policy=json.loads((s.OUT/'balance_policy.json').read_text());pos=(labels==1).any(1);neg=(labels==0).any(1);weights=torch.zeros(len(labels));cats=torch.zeros(len(labels),dtype=torch.long);cats[pos&neg]=1;cats[~pos]=2
    for i,k in enumerate(['easy_positive','mixed_identity','no_match']):weights[cats==i]=policy['weights'][k]
    return weights,cats

def prepare():
 torch.set_num_threads(1);groups=dataset('train');p=torch.cat([g[0][g[3]>=0] for g in groups]);q=torch.stack([g[1] for g in groups]);r={}
 for key,x in [('pair',p),('query',q)]:r[key+'_mean']=x.double().mean(0).float().tolist();r[key+'_std']=x.double().std(0,unbiased=False).clamp_min(.05).float().tolist()
 s.save(s.OUT/'scaler.json',r);print('SCALER TRAIN ONLY',len(groups))
def metrics(m,data):
 size=len(data[0]) if isinstance(data,tuple) else len(data);total=0.;correct=0;nomatch=0;positive=0
 with torch.no_grad():
  for start in range(0,size,128):
   p,q,prior,labels=batch(data,range(start,min(size,start+128)));dp,dq=m(p,q);score=prior+dp;loss=loss_rows(score,dq,labels);total+=float(loss.sum());logits=torch.cat([score.masked_fill(labels<0,-1e9),dq[:,None]],1);choice=logits.argmax(1);has=(labels==1).any(1)
   for i,j in enumerate(choice):correct+=int((j==labels.shape[1] and not has[i]) or (j<labels.shape[1] and labels[i,j]==1))
   nomatch+=int((~has).sum());positive+=int(has.sum())
 return dict(loss=total/size,known_choice_accuracy=correct/size,queries=size,positive_queries=positive,no_match_queries=nomatch)
def main(seed):
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed);scaler=json.loads((s.OUT/'scaler.json').read_text());train=dataset('train');val=dataset('validation');train=batch(train,range(len(train)));val=batch(val,range(len(val)));weights,categories=category_weights(train[3]);m=RankMLP(scaler);assert sum(p.numel() for p in m.parameters())==1330;initial={k:v.clone() for k,v in m.state_dict().items()};opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);gen=torch.Generator().manual_seed(seed);folder=s.OUT/'models'/f's{seed}';folder.mkdir(parents=True,exist_ok=True);best=metrics(m,val);best_epoch=0;state=initial;stale=0;history=[dict(epoch=0,train_loss='',**best)];maxgrads={};orders=[];steps=0;started=time.time()
 for epoch in range(1,61):
  order=torch.randperm(len(train[0]),generator=gen);orders.append(hashlib.sha256(order.numpy().tobytes()).hexdigest());m.train();total=0.
  for ids in order.split(128):
   p,q,prior,labels=batch(train,ids);opt.zero_grad(set_to_none=True);dp,dq=m(p,q);loss=(loss_rows(prior+dp,dq,labels)*weights[ids]).mean();assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5)
   for name,layer in m.named_modules():
    if isinstance(layer,torch.nn.Linear):maxgrads[name]=max(maxgrads.get(name,0.),float(sum(v.grad.square().sum() for v in layer.parameters()).sqrt()))
   opt.step();steps+=1;total+=float(loss.detach())*len(ids)
  m.eval();r=metrics(m,val);history.append(dict(epoch=epoch,train_loss=total/len(train[0]),**r));s.write(folder/'epochs.csv',history)
  if r['loss']<best['loss']-1e-6:best=r;best_epoch=epoch;state={k:v.detach().clone() for k,v in m.state_dict().items()};stale=0
  else:stale+=1
  print(seed,'epoch',epoch,'valCE',round(r['loss'],5),'best',best_epoch,flush=True)
  if stale>=8:break
 changed=any(not torch.equal(state[k],initial[k]) for k in initial);executed_changed=any(not torch.equal(v,initial[k]) for k,v in m.state_dict().items());m.load_state_dict(state);torch.save(dict(state_dict=m.state_dict(),scaler=scaler,seed=seed,best_epoch=best_epoch,balance_policy_sha256=s.digest(s.OUT/'balance_policy.json'),scaler_sha256=s.digest(s.OUT/'scaler.json'),plan_sha256=s.digest(s.OUT/'plan.json')),folder/'best.pt');s.save(folder/'summary.json',dict(seed=seed,parameters=1330,best_epoch=best_epoch,epochs_run=epoch,updates=steps,train_groups=len(train[0]),validation_groups=len(val[0]),initial_validation=history[0],best_validation=best,selected_weights_changed=changed,optimizer_changed_weights=executed_changed,balance_policy_sha256=s.digest(s.OUT/'balance_policy.json'),max_layer_gradient_norms=maxgrads,orders=orders,checkpoint_sha256=s.digest(folder/'best.pt'),seconds=time.time()-started))
 print('TRAIN COMPLETE',seed,best_epoch,best,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=s.SEEDS);a=p.parse_args();main(a.seed)
