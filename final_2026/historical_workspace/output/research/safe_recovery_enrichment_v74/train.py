import common as c
import torch,numpy as np,json,pickle,argparse
from model import RecoveryMLP
def balanced(logit,y):
 values=[]
 for cls in [0,1]:
  mask=y==cls
  if mask.any():values.append(torch.nn.functional.binary_cross_entropy_with_logits(logit[mask],y[mask].float()))
 return torch.stack(values).mean() if values else logit.sum()*0
def measure(m,x,y):
 with torch.no_grad():z=m(x);loss=balanced(z[:,0],y[:,0])+.5*balanced(z[:,1],y[:,1]);s=z.sigmoid();accept=(s[:,0]>=.8)&(s[:,1]<=.2);safe=int((accept&(y[:,0]==1)).sum());unsafe=int((accept&(y[:,0]==0)).sum());risk=int((accept&(y[:,1]==1)).sum())
 return dict(objective=float(loss),accepted_safe=safe,accepted_unsafe=unsafe,accepted_identity_risk=risk,eligible=safe>=1 and unsafe==0 and risk==0)
def main(seed):
 p=c.verify();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed);examples=pickle.load((c.OUT/'examples.pkl').open('rb'));labels=[r for s in p['seeds'] for r in json.loads((c.OUT/f'labels_s{s}.json').read_text())];by={r['case']:r for r in labels};rows=[(r,by[r['case']]) for r in examples if by[r['case']]['safe_label']>=0 or by[r['case']]['risk_label']>=0];train=[r for r in rows if r[0]['phase']=='train'];val=[r for r in rows if r[0]['phase']=='selection'];xx=np.stack([r[0]['features'] for r in train]);mean=xx.mean(0);std=np.maximum(xx.std(0),.05);x=torch.tensor(xx);y=torch.tensor([[r[1]['safe_label'],r[1]['risk_label']] for r in train]);vx=torch.tensor(np.stack([r[0]['features'] for r in val]));vy=torch.tensor([[r[1]['safe_label'],r[1]['risk_label']] for r in val]);assert all((yy[:,0]==cls).any() for yy in [y,vy] for cls in [0,1]),'Need both safe and unsafe labels in train/selection';m=RecoveryMLP(mean,std);assert sum(v.numel() for v in m.parameters())==1554;initial={k:v.clone() for k,v in m.state_dict().items()};best=measure(m,vx,vy);state={k:v.clone() for k,v in initial.items()};best_epoch=0;history=[dict(epoch=0,train_loss=None,**best)];opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);grads={};updates=0
 for epoch in range(1,61):
  order=torch.randperm(len(train),generator=torch.Generator().manual_seed(seed+epoch*10000));total=0.;m.train()
  for ids in order.split(64):
   opt.zero_grad(set_to_none=True);z=m(x[ids]);loss=balanced(z[:,0],y[ids,0])+.5*balanced(z[:,1],y[ids,1]);assert torch.isfinite(loss);loss.backward()
   for name,param in m.named_parameters():grads[name]=max(grads.get(name,0.),float(param.grad.norm()))
   torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();updates+=1;total+=float(loss.detach())
  m.eval();v=measure(m,vx,vy);history.append(dict(epoch=epoch,train_loss=total/((len(train)+63)//64),**v))
  if v['eligible'] and (best_epoch==0 or v['objective']<best['objective']-1e-6):best=v;best_epoch=epoch;state={k:t.detach().clone() for k,t in m.state_dict().items()}
  if epoch%5==0:print('TRAIN',seed,epoch,'eligible',v['eligible'],'safe',v['accepted_safe'],'unsafe',v['accepted_unsafe'],'risk',v['accepted_identity_risk'],'selected',best_epoch,flush=True)
 assert all(v>0 for v in grads.values());folder=c.OUT/'models'/f's{seed}';folder.mkdir(parents=True,exist_ok=True);c.write(folder/'epochs.csv',history);torch.save(dict(state_dict=state,mean=mean,std=std,seed=seed,selected_epoch=best_epoch,plan_sha256=c.sha(c.OUT/'plan.json'),examples_sha256=c.sha(c.OUT/'examples.pkl')),folder/'best.pt');c.save(folder/'summary.json',dict(seed=seed,train_examples=len(train),validation_examples=len(val),epochs=60,updates=updates,parameters=1554,selected_epoch=best_epoch,reject_all_fallback=best_epoch==0,best=best,initial=history[0],gradients=grads,executed_weights_changed=any(not torch.equal(v,initial[k]) for k,v in m.state_dict().items()),selected_weights_changed=any(not torch.equal(v,initial[k]) for k,v in state.items()),sha256=c.sha(folder/'best.pt')));c.verify()
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
