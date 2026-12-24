import common90 as c
import torch,numpy as np,json,pickle,hashlib,argparse
from model82 import load
from net90 import ProtectedNet,tensors
from train88 import targets as oldtargets,losses as oldlosses
def targets(rows):
 t=oldtargets(rows);mask=torch.zeros(len(rows),8,dtype=torch.bool)
 for i,r in enumerate(rows):mask[i,:len(r['protect'])]=torch.tensor(r['protect'])
 t['protect']=mask;return t
def losses(o,x,t,variant):
 total,v=oldlosses(o,x,t);keep=torch.relu(x['base_reward']-o['scores'])[t['protect']];keep=keep.square().mean() if keep.numel() else o['scores'].sum()*0
 if variant in ['loss_only','loss_bound']:total=total+keep
 v['keep']=keep;return total,v
def assess(m,x,t):
 m.eval()
 with torch.no_grad():
  o=m(**x);_,vv=losses(o,x,t,m.variant);mask=t['protect'];neg=(t['y']==0)&x['allowed']&x['candidate_mask']&(x['base_reward']<=0);vv.update(protected_pairs=int(mask.sum()),protected_positive_to_nonpositive=int(((o['scores']<=0)&mask).sum()),protected_floor_reduction=float(torch.relu(x['base_reward']-o['scores'])[mask].mean()) if mask.any() else 0.,prior_rejected_known_negative_to_positive=int(((o['scores']>0)&neg).sum()))
 return {k:float(v) for k,v in vv.items()}
def main(seed,variant):
 p=c.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed);lock=json.loads((c.OUT/'data_lock.json').read_text());assert c.sha(c.OUT/'examples.pkl')==lock['sha256'];rows=pickle.load(open(c.OUT/'examples.pkl','rb'));tr=[r for r in rows if r['phase']=='train'];va=[r for r in rows if r['phase']=='selection'];x=tensors(tr);vx=tensors(va);t=targets(tr);vt=targets(va);g=np.concatenate([r['geometry'] for r in tr]);mean=g.mean(0);std=np.maximum(g.std(0),.05);base,_=load(p['checkpoint']);m=ProtectedNet(base,mean,std,variant,lock['scale_train_only_median']);initial={k:q.detach().clone() for k,q in m.state_dict().items()};initsha=hashlib.sha256(b''.join(v.numpy().tobytes() for k,v in sorted(initial.items()))).hexdigest();ref=json.loads((c.a.OUT/'models/joint'/f's{seed}/summary.json').read_text());assert initsha==ref['initial_state_sha256'];new=[q for n,q in m.named_parameters() if not n.startswith('motion.')];opt=torch.optim.AdamW([dict(params=new,lr=.001),dict(params=list(m.motion.parameters()),lr=.0001)],weight_decay=.0001);kk=[None] if variant=='loss_only' else [0.,.25,.5,.75];history=[];best=None;orders=[];steps=0;gradmax={}
 for k in kk:
  m.kappa=.75 if k is None else k;history.append(dict(epoch=0,kappa=k,**assess(m,vx,vt)))
 for epoch in range(1,21):
  m.train();m.kappa=.75;order=torch.randperm(len(tr),generator=torch.Generator().manual_seed(seed+epoch*10000));orders.append(order.tolist())
  for ii in order.split(64):
   bx={k:v[ii] for k,v in x.items()};bt={k:v[ii] for k,v in t.items()};opt.zero_grad(set_to_none=True);total,_=losses(m(**bx),bx,bt,variant);assert torch.isfinite(total);total.backward()
   for n,q in m.named_parameters():
    assert q.grad is not None and torch.isfinite(q.grad).all();gradmax[n]=max(gradmax.get(n,0.),float(q.grad.norm()))
   torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();steps+=1
  for k in kk:
   m.kappa=.75 if k is None else k;v=assess(m,vx,vt);history.append(dict(epoch=epoch,kappa=k,**v));key=(v['selection_objective'],0 if k is None else k,epoch)
   if best is None or key<best['key']:best=dict(key=key,epoch=epoch,kappa=k,metrics=v,state={n:q.detach().clone() for n,q in m.state_dict().items()})
  if epoch%5==0:print('PROTECT TRAIN',seed,variant,epoch,'best',best['epoch'],best['kappa'],best['metrics'],flush=True)
 folder=c.OUT/'models'/variant/f's{seed}';folder.mkdir(parents=True,exist_ok=True);saved=dict(state_dict=best['state'],mean=mean,std=std,variant=variant,scale=lock['scale_train_only_median'],kappa=.75 if best['kappa'] is None else best['kappa'],seed=seed,epoch=best['epoch'],plan_sha256=c.sha(c.OUT/'plan.json'),data_sha256=c.sha(c.OUT/'examples.pkl'));torch.save(saved,folder/'best.pt');c.write(folder/'epochs.csv',history);m.load_state_dict(best['state']);m.kappa=.75;m.zero_grad(set_to_none=True);o=m(**x);_,parts=losses(o,x,t,variant);idloss=parts['query']+.2*parts['pair']+.1*parts['safety']+(parts['keep'] if variant in ['loss_only','loss_bound'] else 0);idloss.backward();probe={pre:sum(float(q.grad.norm()) for n,q in m.named_parameters() if n.startswith(pre) and q.grad is not None) for pre in ['motion.','proj.','attention.','identity.','no_match.']};assert all(np.isfinite(v) and v>0 for v in probe.values());changes={n:float((best['state'][n]-initial[n]).norm()) for n,q in m.named_parameters()};assert all(v>0 for v in changes.values());orderhash=hashlib.sha256(json.dumps(orders).encode()).hexdigest();assert orderhash==ref['batch_order_sha256']
 c.save(folder/'summary.json',dict(seed=seed,variant=variant,epochs=20,optimizer_updates=steps,selected_epoch=best['epoch'],selected_kappa=best['kappa'],residual_disabled_at_deployment=variant!='loss_only' and best['kappa']==0,scale_train_only=lock['scale_train_only_median'],selected_internal_metrics=best['metrics'],parameters=sum(q.numel() for q in m.parameters()),initial_state_sha256=initsha,batch_order_sha256=orderhash,matched_V88_initialization_and_minibatches=True,identity_only_gradient_norms_at_training_kappa=probe,gradient_max=gradmax,parameter_L2_changes=changes,checkpoint_sha256=c.sha(folder/'best.pt'),training_prefix_only=True));c.verify()
if __name__=='__main__':
 q=argparse.ArgumentParser();q.add_argument('--seed',type=int,required=True);q.add_argument('--variant',choices=['loss_only','bound_only','loss_bound'],required=True);r=q.parse_args();main(r.seed,r.variant)
