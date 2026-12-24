import common as c
import numpy as np,torch,json,argparse,hashlib
from network import loss_rows
from joint_model import initialize

def read(path):
 with np.load(path) as zz:z={k:zz[k] for k in zz.files}
 return [(z['pair'][a:b],z['query'][i],z['labels'][a:b],z['meta'][i]) for i,(a,b) in enumerate(zip(z['offsets'][:-1],z['offsets'][1:]))]
def pack(rows):
 k=max(len(r[2]) for r in rows);p=torch.zeros(len(rows),k,18);q=torch.tensor(np.stack([r[1] for r in rows]));y=torch.full((len(rows),k),-1,dtype=torch.long)
 for i,(pp,qq,yy,meta) in enumerate(rows):p[i,:len(pp)]=torch.from_numpy(pp);y[i,:len(yy)]=torch.tensor(yy,dtype=torch.long)
 return p,q,y

def batches(y,seed,steps):
 pos=torch.nonzero((y==1).any(1)).flatten();neg=torch.nonzero(~(y==1).any(1)).flatten();assert len(pos) and len(neg);g=torch.Generator().manual_seed(seed+53000)
 return [torch.cat([pos[torch.randint(len(pos),(64,),generator=g)],neg[torch.randint(len(neg),(64,),generator=g)]]) for _ in range(steps)]

def metric(m,data):
 losses=[];has=[];correct=[]
 with torch.no_grad():
  for start in range(0,len(data[1]),128):
   pp,qq,y=[x[start:start+128] for x in data];s,no=m(pp,qq);losses.extend(loss_rows(s,no,y).double().tolist());pos=(y==1).any(1);has.extend(pos.tolist());j=torch.cat([s.masked_fill(y<0,-1e9),no[:,None]],1).argmax(1);selected=y.gather(1,j.clamp(max=y.shape[1]-1)[:,None]).squeeze(1);correct.extend((((j==y.shape[1])&~pos)|((j<y.shape[1])&(selected==1))).tolist())
 a=np.asarray(losses);p=np.asarray(has);good=np.asarray(correct);return dict(CE=float(a.mean()),macro_CE=float(.5*a[p].mean()+.5*a[~p].mean()),positive_CE=float(a[p].mean()),no_match_CE=float(a[~p].mean()),no_match_correct=int(good[~p].sum()),no_match_queries=int((~p).sum()),positive_queries=int(p.sum()),**m.values())

def main(seed):
 plan=c.prepare();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);tr=[];va=[]
 for e in plan['base_groups']:(tr if e['phase']=='train' else va).extend(read(e['path']))
 tr.extend(read(plan['hard_data']));train=pack(tr);val=pack(va);orders=batches(train[2],seed,plan['steps']);order_hash=hashlib.sha256(torch.stack(orders).numpy().tobytes()).hexdigest();info=next(m for m in plan['models'] if m['seed']==seed);initial_states=[]
 for arm in plan['arms']:
  joint=arm=='joint_heads';m,meta=initialize(info['path'],joint);initial={k:v.clone() for k,v in m.state_dict().items()};initial_states.append(initial);base_initial={k:v.clone() for k,v in m.base.state_dict().items()};optgroups=[dict(params=[m.log_temperature,m.bias],lr=plan['calibration_lr'])]
  if joint:optgroups.append(dict(params=list(m.base.parameters()),lr=plan['head_lr']))
  opt=torch.optim.Adam(optgroups);best=metric(m,val);best_step=0;state={k:v.clone() for k,v in initial.items()};history=[dict(step=0,train_CE='',**best)];grads={};folder=c.OUT/'models'/arm/f's{seed}';folder.mkdir(parents=True,exist_ok=True)
  for step,ids in enumerate(orders,1):
   m.train();pp,qq,y=[x[ids] for x in train];opt.zero_grad(set_to_none=True);s,no=m(pp,qq);loss=loss_rows(s,no,y).mean();penalty=plan['calibration_identity_regularizer']*(m.log_temperature.square().mean()+m.bias.square())
   if joint:penalty=penalty+plan['head_anchor_regularizer']*sum((v-base_initial[k]).square().sum() for k,v in m.base.named_parameters())/596
   objective=loss+penalty;assert torch.isfinite(objective);objective.backward()
   for name,head in [('motion',m.base.motion),('appearance',m.base.appearance),('gate',m.base.gate),('no_match',m.base.no_match)]:
    gg=[v.grad.square().sum() for v in head.parameters() if v.grad is not None]
    if gg:grads[name]=max(grads.get(name,0),float(sum(gg).sqrt()))
   for name,v in [('temperature',m.log_temperature),('bias',m.bias)]:grads[name]=max(grads.get(name,0),float(v.grad.norm()))
   torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();m.project()
   if step%10==0:
    m.eval();v=metric(m,val);history.append(dict(step=step,train_CE=float(loss.detach()),**v))
    if v['macro_CE']<best['macro_CE']-1e-6:best=v;best_step=step;state={k:x.detach().clone() for k,x in m.state_dict().items()}
  base_final=m.base.state_dict();changed=any(not torch.equal(v,base_initial[k]) for k,v in base_final.items());assert changed==joint
  for k in ['pair_mean','pair_std','query_mean','query_std']:assert torch.equal(base_final[k],base_initial[k])
  if joint:assert all(grads[k]>0 for k in ['motion','appearance','gate','no_match'])
  else:assert all(v.grad is None for v in m.base.parameters())
  c.write(folder/'steps.csv',history);scaler={k:base_initial[k].tolist() for k in ['pair_mean','pair_std','query_mean','query_std']};torch.save(dict(state_dict=state,scaler=scaler,arm=arm,seed=seed,best_step=best_step,plan_sha256=c.sha(c.OUT/'plan.json')),folder/'best.pt');c.save(folder/'summary.json',dict(seed=seed,arm=arm,steps=plan['steps'],draws=plan['steps']*128,train_queries=len(tr),validation_queries=len(va),trainable_parameters=sum(v.numel() for v in m.parameters() if v.requires_grad),batch_order_sha256=order_hash,head_weights_changed_during_training=changed,selected_head_weights_changed=any(not torch.equal(state['base.'+k],base_initial[k]) for k in base_initial),scalers_fixed=True,gradient_max=grads,best_step=best_step,initial_validation=history[0],best_validation=best,checkpoint_sha256=c.sha(folder/'best.pt')));print('TRAINED',seed,arm,'best',best_step,best,flush=True)
 assert all(torch.equal(initial_states[0][k],initial_states[1][k]) for k in initial_states[0]);print('PAIRED JOINT TRAIN COMPLETE',seed,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
