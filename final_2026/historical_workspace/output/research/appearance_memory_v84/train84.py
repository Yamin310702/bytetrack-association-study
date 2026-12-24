import bootstrap84 as c
import torch,numpy as np,pickle,json,argparse,hashlib
from net84 import MemoryNet,tensors

def losses(z,y,lost):
 valid=y>=0;weights=torch.where(lost,3.,1.)[:,None].expand_as(z);parts=[]
 for k in [0,1]:
  mask=y==k
  if mask.any():parts.append((torch.nn.functional.binary_cross_entropy_with_logits(z[mask],y[mask].float(),reduction='none')*weights[mask]).sum()/weights[mask].sum())
 bce=torch.stack(parts).mean();pos=(y==1).any(1);neg=(y==0).any(1);ok=pos&neg;ranking=z.sum()*0
 if ok.any():a=z.masked_fill(y!=1,-1e4).max(1).values;b=z.masked_fill(y!=0,-1e4).max(1).values;w=weights[:,0][ok];ranking=(torch.nn.functional.softplus(.2-a[ok]+b[ok])*w).sum()/w.sum()
 return bce+.2*ranking,bce

def targets(rows):
 y=torch.full((len(rows),8),-1,dtype=torch.long)
 for i,r in enumerate(rows):y[i,:len(r['labels'])]=torch.tensor(r['labels'])
 return y,torch.tensor([r['kind']=='lost' for r in rows])

def assess(m,x,y,lost,mode):
 m.eval()
 with torch.no_grad():z=m(**x,mode=mode);_,b=losses(z,y,lost);s=z.sigmoid();v=y>=0;positive=s>=.8;negative=s<=.2
 return dict(BCE=float(b),known_pairs=int(v.sum()),positive_pairs=int((y==1).sum()),strong_positive_true=int((positive&(y==1)).sum()),strong_positive_false=int((positive&(y==0)).sum()),negative_veto_true=int((negative&(y==0)).sum()),negative_veto_false=int((negative&(y==1)).sum()),uncertain_pairs=int(((s>.2)&(s<.8)&v).sum()))

def main(seed,mode):
 p=c.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed);assert c.sha(c.OUT/'examples.pkl')==json.loads((c.OUT/'data_lock.json').read_text())['sha256'];rows=pickle.load((c.OUT/'examples.pkl').open('rb'));train=[r for r in rows if r['phase']=='train'];val=[r for r in rows if r['phase']=='selection'];trainx=tensors(train);vx=tensors(val);y,lost=targets(train);vy,vlost=targets(val);gg=np.concatenate([r['geometry'] for r in train]);mean=gg.mean(0);std=np.maximum(gg.std(0),.05);m=MemoryNet(mean,std)
 if mode=='single':m.attention.requires_grad_(False)
 initial={k:v.clone() for k,v in m.state_dict().items()};initial_sha=hashlib.sha256(b''.join(v.numpy().tobytes() for k,v in sorted(initial.items()))).hexdigest();orders=[];opt=torch.optim.AdamW([v for v in m.parameters() if v.requires_grad],lr=.001,weight_decay=.0001);history=[dict(epoch=0,train_BCE=assess(m,trainx,y,lost,mode)['BCE'],**{'validation_'+k:v for k,v in assess(m,vx,vy,vlost,mode).items()})];best=None;grads={};updates=0
 for epoch in range(1,31):
  m.train();order=torch.randperm(len(train),generator=torch.Generator().manual_seed(seed+epoch*10000))
  orders.append(order.tolist())
  for ix in order.split(64):
   opt.zero_grad(set_to_none=True);z=m(**{k:v[ix] for k,v in trainx.items()},mode=mode);loss,bce=losses(z,y[ix],lost[ix]);assert torch.isfinite(loss);loss.backward()
   for name,q in m.named_parameters():
    if q.requires_grad:assert q.grad is not None and torch.isfinite(q.grad).all();grads[name]=max(grads.get(name,0.),float(q.grad.norm()))
   torch.nn.utils.clip_grad_norm_([q for q in m.parameters() if q.requires_grad],5);opt.step();updates+=1
  a=assess(m,trainx,y,lost,mode);b=assess(m,vx,vy,vlost,mode);history.append(dict(epoch=epoch,train_BCE=a['BCE'],**{'validation_'+k:v for k,v in b.items()}))
  if best is None or b['BCE']<best[1]['BCE']:best=(epoch,b,{k:v.detach().clone() for k,v in m.state_dict().items()})
  if epoch%10==0:print('TRAIN',mode,seed,epoch,'train',a['BCE'],'selection',b,flush=True)
 folder=c.OUT/'models'/mode/f's{seed}';folder.mkdir(parents=True,exist_ok=True);torch.save(dict(state_dict=best[2],mean=mean,std=std,seed=seed,mode=mode,epoch=best[0],plan_sha256=c.sha(c.OUT/'plan.json'),data_sha256=c.sha(c.OUT/'examples.pkl')),folder/'best.pt');c.write(folder/'epochs.csv',history);assert all(v>0 for v in grads.values());changes={name:float((best[2][name]-value).norm()) for name,value in initial.items() if name in grads};assert all(v>0 for v in changes.values());c.save(folder/'summary.json',dict(mode=mode,seed=seed,epochs=30,selected_epoch=best[0],optimizer_updates=updates,parameters=sum(q.numel() for q in m.parameters()),trainable_parameters=sum(q.numel() for q in m.parameters() if q.requires_grad),train_groups=len(train),selection_groups=len(val),selected_validation=best[1],gradient_max=grads,parameter_L2_changes=changes,weights_updated=True,initial_state_sha256=initial_sha,batch_order_sha256=hashlib.sha256(json.dumps(orders).encode()).hexdigest(),single_attention_frozen_expected=mode=='single',checkpoint_sha256=c.sha(folder/'best.pt')));m.load_state_dict(best[2]);m.eval()
 with torch.no_grad():scores=m(**vx,mode=mode).sigmoid().numpy()
 c.write(folder/'selection_predictions.csv',[dict(case=r['case'],kind=r['kind'],candidate=j,label=int(r['labels'][j]),score=float(scores[i,j]),base_gate_allowed=bool(r['allowed'][j])) for i,r in enumerate(val) for j in range(len(r['labels']))]);c.verify()
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);a.add_argument('--mode',choices=['single','memory8'],required=True);z=a.parse_args();main(z.seed,z.mode)
