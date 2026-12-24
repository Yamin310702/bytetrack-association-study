import boot as b
import torch,numpy as np,pickle,json,argparse
from net import ContextMLP
from model import load as loadold
def balanced(z,y):
 parts=[torch.nn.functional.binary_cross_entropy_with_logits(z[y==k],y[y==k].float()) for k in [0,1] if (y==k).any()];return torch.stack(parts).mean() if parts else z.sum()*0
def measure(m,x,y,gate):
 with torch.no_grad():z=m(x);loss=balanced(z[:,0],y[:,0])+.5*balanced(z[:,1],y[:,1]);s=z.sigmoid();accept=(s[:,0]>=.8)&(s[:,1]<=.2);safe=int((accept&(y[:,0]==1)).sum());unsafe=int((accept&(y[:,0]==0)).sum());risk=int((accept&(y[:,1]==1)).sum());joint=accept&gate
 return dict(objective=float(loss),accepted_safe=safe,accepted_unsafe=unsafe,accepted_risk=risk,intersection_safe=int((joint&(y[:,0]==1)).sum()),intersection_unsafe=int((joint&(y[:,0]==0)).sum()),intersection_risk=int((joint&(y[:,1]==1)).sum()),eligible=safe>=1 and unsafe==0 and risk==0)
def main(seed,arm):
 p=b.verify();b.numpy_compat();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed);dim=46 if arm=='temporal' else 54;params=2066 if arm=='temporal' else 2322;lock=json.loads((b.OUT/'feature_lock.json').read_text());assert b.sha(b.OUT/'examples.pkl')==lock['sha256'];examples=pickle.load((b.OUT/'examples.pkl').open('rb'));by={r['case']:r for r in json.loads((b.V76/'results/labels.json').read_text())};rows=[(r,by[r['case']]) for r in examples if by[r['case']]['safe_label']>=0 or by[r['case']]['risk_label']>=0];train=[r for r in rows if r[0]['phase']=='train'];val=[r for r in rows if r[0]['phase']=='selection'];xx=np.stack([r[0]['features'][:dim] for r in train]);mean=xx.mean(0);std=np.maximum(xx.std(0),.05);x=torch.tensor(xx);y=torch.tensor([[r[1]['safe_label'],r[1]['risk_label']] for r in train]);vx=torch.tensor(np.stack([r[0]['features'][:dim] for r in val]));vy=torch.tensor([[r[1]['safe_label'],r[1]['risk_label']] for r in val]);oldmodels={s:loadold(b.c.OUT/'models'/f's{s}'/'best.pt')[0] for s in p['seeds']};gate=[]
 with torch.no_grad():
  for r,label in val:
   s=oldmodels[r['seed']](torch.tensor(r['original_features'])[None]).sigmoid()[0];gate.append(bool(s[0]>=.8 and s[1]<=.2))
 gate=torch.tensor(gate);m=ContextMLP(mean,std);assert sum(t.numel() for t in m.parameters())==params;initial={k:v.clone() for k,v in m.state_dict().items()};state={k:v.clone() for k,v in initial.items()};best=measure(m,vx,vy,gate);best_epoch=0;history=[dict(epoch=0,train_loss=None,**best)];opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);grads={};updates=0;diag=None;diag_epoch=None;diag_state=None
 for epoch in range(1,61):
  total=0.;m.train();order=torch.randperm(len(train),generator=torch.Generator().manual_seed(seed+epoch*10000))
  for ids in order.split(64):
   opt.zero_grad(set_to_none=True);z=m(x[ids]);loss=balanced(z[:,0],y[ids,0])+.5*balanced(z[:,1],y[ids,1]);assert torch.isfinite(loss);loss.backward()
   for name,param in m.named_parameters():grads[name]=max(grads.get(name,0.),float(param.grad.norm()))
   torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();updates+=1;total+=float(loss.detach())
  m.eval();v=measure(m,vx,vy,gate);history.append(dict(epoch=epoch,train_loss=total/((len(train)+63)//64),**v))
  if diag is None or v['objective']<diag['objective']:diag=v;diag_epoch=epoch;diag_state={k:t.detach().clone() for k,t in m.state_dict().items()}
  if v['eligible'] and (best_epoch==0 or v['objective']<best['objective']-1e-6):best=v;best_epoch=epoch;state={k:t.detach().clone() for k,t in m.state_dict().items()}
  if epoch%10==0:print('TRAIN',arm,seed,epoch,v,'selected',best_epoch,flush=True)
 assert all(v>0 for v in grads.values());folder=b.OUT/'models'/arm/f's{seed}';folder.mkdir(parents=True,exist_ok=True)
 def checkpoint(name,ss,epoch,diagnostic):torch.save(dict(state_dict=ss,mean=mean,std=std,seed=seed,arm=arm,input_dimension=dim,selected_epoch=epoch,diagnostic_only=diagnostic,plan_sha256=b.sha(b.OUT/'plan.json'),features_sha256=b.sha(b.OUT/'examples.pkl')),folder/name)
 checkpoint('best.pt',state,best_epoch,False);checkpoint('diagnostic_min_BCE.pt',diag_state,diag_epoch,True);checkpoint('trained_epoch60.pt',m.state_dict(),60,True);b.write(folder/'epochs.csv',history);predictions=[]
 for name,ss in [('selected',state),('diagnostic_min_BCE',diag_state)]:
  m.load_state_dict(ss)
  with torch.no_grad():scores=m(vx).sigmoid().numpy()
  for (case,label),s,g in zip(val,scores,gate.tolist()):predictions.append(dict(checkpoint=name,case=case['case'],data_seed=case['seed'],sequence=case['sequence'],frame=case['frame'],category=label.get('category','original_V74'),safe_label=label['safe_label'],risk_label=label['risk_label'],safe_score=float(s[0]),risk_score=float(s[1]),accepted=bool(s[0]>=.8 and s[1]<=.2),V74_singleton_gate=g))
 b.write(folder/'validation_predictions.csv',predictions);b.save(folder/'summary.json',dict(arm=arm,seed=seed,inputs=dim,parameters=params,epochs=60,updates=updates,train_rows=len(train),validation_rows=len(val),selected_epoch=best_epoch,reject_all_fallback=best_epoch==0,best=best,diagnostic_min_BCE_epoch=diag_epoch,diagnostic_min_BCE=diag,gradients=grads,executed_weights_changed=True,selected_weights_changed=any(not torch.equal(v,initial[k]) for k,v in state.items()),sha256=b.sha(folder/'best.pt'),diagnostic_sha256=b.sha(folder/'diagnostic_min_BCE.pt'),epoch60_sha256=b.sha(folder/'trained_epoch60.pt')));b.verify()
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);a.add_argument('--arm',choices=['temporal','context'],required=True);z=a.parse_args();main(z.seed,z.arm)
