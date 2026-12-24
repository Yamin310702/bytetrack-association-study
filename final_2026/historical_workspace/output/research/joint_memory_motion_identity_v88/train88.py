import common88 as a
import torch,numpy as np,pickle,json,argparse,hashlib
from net88 import JointNet,tensors
from model82 import load

def targets(rr):
 y=torch.full((len(rr),8),-1,dtype=torch.long)
 for i,r in enumerate(rr):y[i,:len(r['labels'])]=torch.tensor(r['labels'])
 return dict(y=y,complete=torch.tensor([r['complete'] for r in rr]),motion_ok=torch.tensor([r['motion_ok'] for r in rr]),motion_target=torch.tensor(np.array([r['motion_target'] for r in rr])),teacher=torch.tensor(np.array([r['motion_teacher'] for r in rr])))

def losses(o,x,t):
 z=o['scores'];y=t['y'];mask=x['allowed']&x['candidate_mask'];pos=(y==1)&mask;unknown=(y<0)&mask;valid=t['complete']&mask.any(1)&(pos.any(1)|~unknown.any(1));allz=torch.cat((z.masked_fill(~mask,-1e4),torch.zeros(len(z),1)),1);logp=allz.log_softmax(1);positive_mass=torch.logsumexp(logp[:,:8].masked_fill(~pos,-1e4),1);query=torch.where(pos.any(1),-positive_mass,-logp[:,8]);q=query[valid].mean() if valid.any() else z.sum()*0;parts=[]
 for k in [0,1]:
  m=y==k
  if m.any():parts.append(torch.nn.functional.binary_cross_entropy_with_logits(z[m],y[m].float()))
 pair=torch.stack(parts).mean() if parts else z.sum()*0;mo=t['motion_ok'];motion=torch.nn.functional.smooth_l1_loss(o['displacement'][mo],t['motion_target'][mo]) if mo.any() else z.sum()*0;distill=torch.nn.functional.smooth_l1_loss(o['displacement'],t['teacher']);safe=(y==0)&(x['base_reward']<=0);safety=torch.nn.functional.softplus(.2+z[safe]).mean() if safe.any() else z.sum()*0;total=q+.2*pair+.1*motion+.05*distill+.1*safety;return total,dict(query=q,pair=pair,motion=motion,distill=distill,safety=safety,selection_objective=q+.2*pair+.1*motion,query_count=int(valid.sum()))

def assess(m,x,t):
 m.eval()
 with torch.no_grad():_,v=losses(m(**x),x,t)
 return {k:float(vv) for k,vv in v.items()}

def main(seed,mode):
 p=a.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed);assert a.sha(a.OUT/'examples.pkl')==json.loads((a.OUT/'data_lock.json').read_text())['sha256'];rows=pickle.load(open(a.OUT/'examples.pkl','rb'));train=[r for r in rows if r['phase']=='train'];val=[r for r in rows if r['phase']=='selection'];x=tensors(train);vx=tensors(val);t=targets(train);vt=targets(val);g=np.concatenate([r['geometry'] for r in train]);mean=g.mean(0);std=np.maximum(g.std(0),.05);pretrained,_=load(p['checkpoint']);m=JointNet(pretrained,mean,std)
 if mode=='frozen_motion':m.motion.requires_grad_(False)
 initial={k:v.detach().clone() for k,v in m.state_dict().items()};initsha=hashlib.sha256(b''.join(v.numpy().tobytes() for k,v in sorted(initial.items()))).hexdigest();new=[q for n,q in m.named_parameters() if not n.startswith('motion.')];groups=[dict(params=new,lr=.001)]
 if mode=='joint':groups.append(dict(params=list(m.motion.parameters()),lr=.0001))
 opt=torch.optim.AdamW(groups,weight_decay=.0001);history=[dict(epoch=0,**assess(m,vx,vt))];best=None;grads={};orders=[];steps=0
 for epoch in range(1,21):
  m.train();order=torch.randperm(len(train),generator=torch.Generator().manual_seed(seed+epoch*10000));orders.append(order.tolist())
  for ii in order.split(64):
   bx={k:v[ii] for k,v in x.items()};bt={k:v[ii] for k,v in t.items()};opt.zero_grad(set_to_none=True);total,_=losses(m(**bx),bx,bt);assert torch.isfinite(total);total.backward()
   for name,q in m.named_parameters():
    if q.requires_grad:assert q.grad is not None and torch.isfinite(q.grad).all();grads[name]=max(grads.get(name,0.),float(q.grad.norm()))
   torch.nn.utils.clip_grad_norm_([q for q in m.parameters() if q.requires_grad],5);opt.step();steps+=1
  v=assess(m,vx,vt);history.append(dict(epoch=epoch,**v))
  if best is None or v['selection_objective']<best[1]['selection_objective']:best=(epoch,v,{k:q.detach().clone() for k,q in m.state_dict().items()})
  if epoch%5==0:print('JOINT TRAIN',seed,mode,epoch,v,flush=True)
 folder=a.OUT/'models'/mode/f's{seed}';folder.mkdir(parents=True,exist_ok=True);torch.save(dict(state_dict=best[2],mean=mean,std=std,mode=mode,seed=seed,epoch=best[0],plan_sha256=a.sha(a.OUT/'plan.json'),data_sha256=a.sha(a.OUT/'examples.pkl')),folder/'best.pt');a.write(folder/'epochs.csv',history);m.load_state_dict(best[2]);m.zero_grad(set_to_none=True);o=m(**x);_,parts=losses(o,x,t);identity_only=parts['query']+.2*parts['pair']+.1*parts['safety'];identity_only.backward();probe={}
 for prefix in ['motion.','proj.','attention.','identity.','no_match.']:
  probe[prefix]=sum(float(q.grad.norm()) for n,q in m.named_parameters() if n.startswith(prefix) and q.grad is not None)
  if prefix!='motion.' or mode=='joint':assert probe[prefix]>0,(mode,prefix,'identity gradient absent')
 changes={n:float((best[2][n]-initial[n]).norm()) for n,q in m.named_parameters()};assert all(v>0 for n,v in changes.items() if not(n.startswith('motion.') and mode=='frozen_motion'))
 if mode=='frozen_motion':assert all(v==0 for n,v in changes.items() if n.startswith('motion.'))
 a.save(folder/'summary.json',dict(seed=seed,mode=mode,epochs=20,optimizer_updates=steps,selected_epoch=best[0],selected_internal_metrics=best[1],epoch0=history[0],parameters=sum(q.numel() for q in m.parameters()),trainable_parameters=sum(q.numel() for q in m.parameters() if q.requires_grad),initial_state_sha256=initsha,batch_order_sha256=hashlib.sha256(json.dumps(orders).encode()).hexdigest(),identity_only_gradient_norms=probe,gradient_max=grads,parameter_L2_changes=changes,checkpoint_sha256=a.sha(folder/'best.pt'),no_DanceTrack_data=True));a.verify()
if __name__=='__main__':
 q=argparse.ArgumentParser();q.add_argument('--seed',type=int,required=True);q.add_argument('--mode',choices=['joint','frozen_motion'],required=True);args=q.parse_args();main(args.seed,args.mode)
