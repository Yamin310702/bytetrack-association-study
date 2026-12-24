import common as c
import json,argparse,hashlib

def main(seed):
 p=c.verify();c.setup();import torch,data
 from network import load,loss_rows
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);old,new,val=data.load();train=data.pack(old+new);validation=data.pack(val);hard=data.pack(new);e=next(e for e in p['models'] if e['seed']==seed);summaries=[]
 def metric(m,ds):
  losses=[];correct=0
  with torch.no_grad():
   for start in range(0,len(ds[1]),128):
    pp,qq,prior,y=data.batch(ds,slice(start,start+128));dp,dq=m(pp,qq);s=prior+dp;l=loss_rows(s,dq,y);losses.extend(l.double().tolist());logits=torch.cat([s.masked_fill(y<0,-1e9),dq[:,None]],1);idx=logits.argmax(1);has=(y==1).any(1);selected=y.gather(1,idx.clamp(max=y.shape[1]-1)[:,None]).squeeze(1);correct+=int((((idx==y.shape[1])&~has)|((idx<y.shape[1])&(selected==1))).sum())
  return dict(CE=sum(losses)/len(losses),choice_accuracy=correct/len(losses),queries=len(losses))
 for arm in p['arms']:
  torch.manual_seed(seed);m,_=load(e['path']);m.requires_grad_(True);initial={k:v.clone() for k,v in m.state_dict().items()};statehash=hashlib.sha256(b''.join(k.encode()+initial[k].numpy().tobytes() for k in sorted(initial))).hexdigest();optimizer=torch.optim.AdamW(m.parameters(),lr=1e-5,weight_decay=1e-4);first=metric(m,validation);best=first;best_epoch=0;best_state={k:v.clone() for k,v in initial.items()};history=[dict(epoch=0,train_CE='',validation_CE=first['CE'],validation_accuracy=first['choice_accuracy'],mined_training_CE=metric(m,hard)['CE'])];grads={};steps=0;folder=c.OUT/'models'/arm/f's{seed}';folder.mkdir(parents=True,exist_ok=True)
  for epoch in range(1,11):
   control,experiment=data.orders(seed,epoch);order=control if arm=='old_control' else experiment;total=0.;m.train()
   for ids in order.split(128):
    pp,qq,prior,y=data.batch(train,ids);optimizer.zero_grad(set_to_none=True);dp,dq=m(pp,qq);loss=loss_rows(prior+dp,dq,y).mean();assert torch.isfinite(loss);loss.backward()
    for name,layer in m.named_modules():
     if isinstance(layer,torch.nn.Linear):grads[name]=max(grads.get(name,0.),float(sum(v.grad.square().sum() for v in layer.parameters()).sqrt()))
    torch.nn.utils.clip_grad_norm_(m.parameters(),5);optimizer.step();steps+=1;total+=float(loss.detach())*len(ids)
   m.eval();v=metric(m,validation);history.append(dict(epoch=epoch,train_CE=total/20224,validation_CE=v['CE'],validation_accuracy=v['choice_accuracy'],mined_training_CE=metric(m,hard)['CE']));c.write(folder/'epochs.csv',history)
   if v['CE']<best['CE']-1e-6:best=v;best_epoch=epoch;best_state={k:v.clone() for k,v in m.state_dict().items()}
   print(seed,arm,epoch,'valCE',round(v['CE'],7),'best',best_epoch,flush=True)
  final={k:v.detach().clone() for k,v in m.state_dict().items()};assert steps==1580 and all(v>0 for v in grads.values());assert any(not torch.equal(v,initial[k]) for k,v in final.items());scaler={k:initial[k].tolist() for k in ['pair_mean','pair_std','query_mean','query_std']}
  for k in scaler:assert torch.equal(initial[k],final[k]) and torch.equal(initial[k],best_state[k])
  meta=dict(scaler=scaler,seed=seed,arm=arm,plan_sha256=c.sha(c.OUT/'plan.json'),initial_sha256=e['sha256']);torch.save(dict(state_dict=best_state,epoch=best_epoch,role='validation_selected',**meta),folder/'best.pt');torch.save(dict(state_dict=final,epoch=10,role='fixed_final_diagnostic',**meta),folder/'final.pt');s=dict(seed=seed,arm=arm,epochs=10,updates=1580,parameters=sum(v.numel() for v in m.parameters()),best_epoch=best_epoch,initial_tensor_state_sha256=statehash,initial_validation=first,best_validation=best,selected_weights_changed=any(not torch.equal(v,initial[k]) for k,v in best_state.items()),max_layer_gradient_norms=grads,scalers_fixed=True,optimizer_changed_weights=True,best_sha256=c.sha(folder/'best.pt'),final_sha256=c.sha(folder/'final.pt'));c.save(folder/'summary.json',s);summaries.append(s)
 assert summaries[0]['initial_tensor_state_sha256']==summaries[1]['initial_tensor_state_sha256'] and summaries[0]['initial_validation']==summaries[1]['initial_validation'];c.save(c.OUT/'completion'/f'train_{seed}.json',summaries)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
