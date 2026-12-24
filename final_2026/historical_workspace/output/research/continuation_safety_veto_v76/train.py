import boot as b
import torch,numpy as np,pickle,json,argparse
from model import RecoveryMLP,load
def balanced(z,y):
 vals=[torch.nn.functional.binary_cross_entropy_with_logits(z[y==cl],y[y==cl].float()) for cl in [0,1] if (y==cl).any()];return torch.stack(vals).mean() if vals else z.sum()*0
def measure(m,x,y,oldgate):
 with torch.no_grad():z=m(x);loss=balanced(z[:,0],y[:,0])+.5*balanced(z[:,1],y[:,1]);s=z.sigmoid();accept=(s[:,0]>=.8)&(s[:,1]<=.2);safe=int((accept&(y[:,0]==1)).sum());unsafe=int((accept&(y[:,0]==0)).sum());risk=int((accept&(y[:,1]==1)).sum());joint=accept&oldgate
 return dict(objective=float(loss),accepted_safe=safe,accepted_unsafe=unsafe,accepted_risk=risk,intersection_safe=int((joint&(y[:,0]==1)).sum()),intersection_unsafe=int((joint&(y[:,0]==0)).sum()),intersection_risk=int((joint&(y[:,1]==1)).sum()),eligible=safe>=1 and unsafe==0 and risk==0)
def main(seed):
 p=b.verify();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed);lock=json.loads((b.OUT/'training_lock.json').read_text());assert b.sha(b.OUT/'examples.pkl')==lock['examples_sha256'] and b.sha(b.OUT/'labels.json')==lock['labels_sha256'];ex=pickle.load((b.OUT/'examples.pkl').open('rb'));by={r['case']:r for r in json.loads((b.OUT/'labels.json').read_text())};rr=[(r,by[r['case']]) for r in ex if by[r['case']]['safe_label']>=0 or by[r['case']]['risk_label']>=0];tr=[r for r in rr if r[0]['phase']=='train'];va=[r for r in rr if r[0]['phase']=='selection'];xx=np.stack([r[0]['features'] for r in tr]);mean=xx.mean(0);std=np.maximum(xx.std(0),.05);x=torch.tensor(xx);y=torch.tensor([[r[1]['safe_label'],r[1]['risk_label']] for r in tr]);vx=torch.tensor(np.stack([r[0]['features'] for r in va]));vy=torch.tensor([[r[1]['safe_label'],r[1]['risk_label']] for r in va]);oldgate=[]
 oldmodels={s:load(b.c.OUT/'models'/f's{s}'/'best.pt')[0] for s in p['seeds']}
 with torch.no_grad():
  for r,l in va:
   ss=oldmodels[r['seed']](torch.tensor(r['features'])[None]).sigmoid()[0];oldgate.append(bool(ss[0]>=.8 and ss[1]<=.2))
 oldgate=torch.tensor(oldgate);m=RecoveryMLP(mean,std);assert sum(t.numel() for t in m.parameters())==1554;init={k:v.clone() for k,v in m.state_dict().items()};state={k:v.clone() for k,v in init.items()};best=measure(m,vx,vy,oldgate);ep=0;hist=[dict(epoch=0,train_loss=None,**best)];opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);grads={};updates=0
 for epoch in range(1,61):
  total=0.;m.train();order=torch.randperm(len(tr),generator=torch.Generator().manual_seed(seed+epoch*10000))
  for ids in order.split(64):
   opt.zero_grad(set_to_none=True);z=m(x[ids]);loss=balanced(z[:,0],y[ids,0])+.5*balanced(z[:,1],y[ids,1]);assert torch.isfinite(loss);loss.backward()
   for name,v in m.named_parameters():grads[name]=max(grads.get(name,0.),float(v.grad.norm()))
   torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();updates+=1;total+=float(loss.detach())
  m.eval();v=measure(m,vx,vy,oldgate);hist.append(dict(epoch=epoch,train_loss=total/((len(tr)+63)//64),**v))
  if v['eligible'] and (ep==0 or v['objective']<best['objective']-1e-6):best=v;ep=epoch;state={k:t.detach().clone() for k,t in m.state_dict().items()}
  if epoch%10==0:print('EPOCH',seed,epoch,v,'selected',ep,flush=True)
 assert all(v>0 for v in grads.values());folder=b.OUT/'models'/f's{seed}';folder.mkdir(parents=True,exist_ok=True);torch.save(dict(state_dict=state,mean=mean,std=std,seed=seed,selected_epoch=ep,plan_sha256=b.sha(b.OUT/'plan.json')),folder/'best.pt');b.write(folder/'epochs.csv',hist);b.save(folder/'summary.json',dict(seed=seed,epochs=60,train_rows=len(tr),validation_rows=len(va),updates=updates,parameters=1554,selected_epoch=ep,reject_all_fallback=ep==0,best=best,gradients=grads,executed_weights_changed=any(not torch.equal(v,init[k]) for k,v in m.state_dict().items()),selected_weights_changed=any(not torch.equal(v,init[k]) for k,v in state.items()),sha256=b.sha(folder/'best.pt')));b.verify()
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
