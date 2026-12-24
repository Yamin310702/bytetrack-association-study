import common92 as c
import torch,numpy as np,json,pickle,hashlib,argparse
from model82 import load
from net90 import ProtectedNet,tensors
from loss92 import targets,losses,assess

def main(seed):
 p=c.verify();assert seed in p['seeds'];torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed);rows=pickle.load(open(p['examples_path'],'rb'));tr=[r for r in rows if r['phase']=='train'];va=[r for r in rows if r['phase']=='selection'];x=tensors(tr);vx=tensors(va);t=targets(tr);vt=targets(va);g=np.concatenate([r['geometry'] for r in tr]);mean=g.mean(0);std=np.maximum(g.std(0),.05);base,_=load(p['checkpoint']);m=ProtectedNet(base,mean,std,'pair_rank',p['scale']);initial={k:q.detach().clone() for k,q in m.state_dict().items()};initsha=hashlib.sha256(b''.join(v.numpy().tobytes() for k,v in sorted(initial.items()))).hexdigest();ref=json.loads((c.a.OUT/'models/bound_only'/f's{seed}/summary.json').read_text());assert initsha==ref['initial_state_sha256'];new=[q for n,q in m.named_parameters() if not n.startswith('motion.')];opt=torch.optim.AdamW([dict(params=new,lr=.001),dict(params=list(m.motion.parameters()),lr=.0001)],weight_decay=.0001);history=[];best=None;orders=[];steps=0;gradmax={}
 for k in [0.,.25,.5,.75]:m.kappa=k;history.append(dict(epoch=0,kappa=k,**assess(m,vx,vt)))
 for epoch in range(1,21):
  m.train();m.kappa=.75;order=torch.randperm(len(tr),generator=torch.Generator().manual_seed(seed+epoch*10000));orders.append(order.tolist())
  for ii in order.split(64):
   bx={k:v[ii] for k,v in x.items()};bt={k:v[ii] for k,v in t.items()};opt.zero_grad(set_to_none=True);total,_=losses(m(**bx),bx,bt);assert torch.isfinite(total);total.backward()
   for n,q in m.named_parameters():assert q.grad is not None and torch.isfinite(q.grad).all();gradmax[n]=max(gradmax.get(n,0.),float(q.grad.norm()))
   torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();steps+=1
  for k in [0.,.25,.5,.75]:
   m.kappa=k;v=assess(m,vx,vt);history.append(dict(epoch=epoch,kappa=k,**v));key=(v['selection_objective'],k,epoch)
   if best is None or key<best['key']:best=dict(key=key,epoch=epoch,kappa=k,metrics=v,state={n:q.detach().clone() for n,q in m.state_dict().items()})
  if epoch%5==0:print('RANK TRAIN',seed,epoch,'best',best['epoch'],best['kappa'],best['metrics'],flush=True)
 folder=c.OUT/'models'/f's{seed}';folder.mkdir(parents=True,exist_ok=True);saved=dict(state_dict=best['state'],mean=mean,std=std,variant='pair_rank',scale=p['scale'],kappa=best['kappa'],seed=seed,epoch=best['epoch'],plan_sha256=c.sha(c.OUT/'plan.json'),data_sha256=p['examples_sha256']);torch.save(saved,folder/'best.pt');c.write(folder/'epochs.csv',history);m.load_state_dict(best['state']);m.kappa=.75;m.zero_grad(set_to_none=True);_,parts=losses(m(**x),x,t);identity=parts['query']+.2*parts['pair']+.1*parts['safety']+parts['rank'];identity.backward();probe={pre:sum(float(q.grad.norm()) for n,q in m.named_parameters() if n.startswith(pre) and q.grad is not None) for pre in ['motion.','proj.','attention.','identity.','no_match.']};assert all(np.isfinite(v) and v>0 for v in probe.values());changes={n:float((best['state'][n]-initial[n]).norm()) for n,q in m.named_parameters()};assert all(v>0 for v in changes.values());orderhash=hashlib.sha256(json.dumps(orders).encode()).hexdigest();assert orderhash==ref['batch_order_sha256'];m.kappa=best['kappa'];selected_train=assess(m,x,t)
 c.save(folder/'summary.json',dict(seed=seed,epochs=20,optimizer_updates=steps,selected_epoch=best['epoch'],selected_kappa=best['kappa'],residual_disabled_at_deployment=best['kappa']==0,selected_internal_metrics=best['metrics'],selected_train_metrics=selected_train,parameters=sum(q.numel() for q in m.parameters()),initial_state_sha256=initsha,batch_order_sha256=orderhash,matched_bound_only_initialization_and_minibatches=True,identity_and_rank_gradient_norms=probe,gradient_max=gradmax,parameter_L2_changes=changes,checkpoint_sha256=c.sha(folder/'best.pt'),training_prefix_only=True));c.verify()
if __name__=='__main__':
 q=argparse.ArgumentParser();q.add_argument('--seed',type=int,required=True);r=q.parse_args();main(r.seed)
