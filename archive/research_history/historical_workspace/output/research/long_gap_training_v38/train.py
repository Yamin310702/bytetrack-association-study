import common as c
import argparse,json,time,hashlib

def main(seed):
 plan=c.verify();assert seed in plan['seeds'];assert c.sha(c.OUT/'amendment1.json')==json.loads((c.OUT/'amendment1_lock.json').read_text())['sha256'];c.setup();import torch
 from network import load,loss_rows
 import data
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed);old=data.groups('old','train');natural=data.groups('natural','train');sim=data.groups('simulated','train');jitter=data.groups('jitter','train');long=natural+sim+jitter;assert len(old)==20192 and long;train=data.pack(old+long);oldval=data.groups('old','validation');natval=data.groups('natural','validation');simval=data.groups('simulated','validation');jitterval=data.groups('jitter','validation');assert len(oldval)==2577;validation=data.pack(oldval+natval+simval+jitterval);boundaries=[len(oldval),len(oldval)+len(natval),len(oldval)+len(natval)+len(simval),len(oldval)+len(natval)+len(simval)+len(jitterval)];entry=next(e for e in plan['models'] if e['seed']==seed)
 def metrics(m):
  sums=[0.,0.,0.,0.];correct=0;total=boundaries[-1]
  with torch.no_grad():
   for start in range(0,total,128):
    stop=min(total,start+128);p,q,prior,labels=data.batch(validation,slice(start,stop));dp,dq=m(p,q);scores=prior+dp;loss=loss_rows(scores,dq,labels);logits=torch.cat([scores.masked_fill(labels<0,-1e9),dq[:,None]],1);choice=logits.argmax(1);has=(labels==1).any(1);selected=labels.gather(1,choice.clamp(max=labels.shape[1]-1)[:,None]).squeeze(1);correct+=int((((choice==labels.shape[1])&~has)|((choice<labels.shape[1])&(selected==1))).sum())
    for j,(lo,hi) in enumerate(zip([0]+boundaries[:-1],boundaries)):
     a=max(start,lo);b=min(stop,hi)
     if b>a:sums[j]+=float(loss[a-start:b-start].double().sum())
  sizes=[len(oldval),len(natval),len(simval),len(jitterval)];return dict(loss=sum(sums)/total,old_CE=sums[0]/sizes[0],natural_long_CE=sums[1]/sizes[1] if sizes[1] else None,simulated_long_CE=sums[2]/sizes[2] if sizes[2] else None,jitter_long_CE=sums[3]/sizes[3] if sizes[3] else None,known_choice_accuracy=correct/total,queries=total)
 paired=[]
 for arm in plan['arms']:
  torch.manual_seed(seed);m,_=load(entry['path']);m.requires_grad_(True);assert sum(p.numel() for p in m.parameters())==1330;initial={k:v.clone() for k,v in m.state_dict().items()};statehash=hashlib.sha256(b''.join(k.encode()+initial[k].numpy().tobytes() for k in sorted(initial))).hexdigest();opt=torch.optim.AdamW(m.parameters(),lr=.0001,weight_decay=.0001);first=metrics(m);best=first;best_epoch=0;state={k:v.clone() for k,v in initial.items()};history=[dict(epoch=0,train_loss='',**first)];grads={};orders=[];steps=0;started=time.time();folder=c.OUT/'models'/arm/f's{seed}';folder.mkdir(parents=True,exist_ok=True)
  for epoch in range(1,21):
   oldorder,neworder,pos=data.orders(seed,epoch,len(old),len(long));order=oldorder if arm=='old_data_control' else neworder;orders.append(dict(epoch=epoch,order_sha256=hashlib.sha256(order.numpy().tobytes()).hexdigest(),paired_old_positions=13818,replaced_positions=0 if arm=='old_data_control' else 4606));m.train();total=0.
   for ids in order.split(128):
    p,q,prior,labels=data.batch(train,ids);opt.zero_grad(set_to_none=True);dp,dq=m(p,q);loss=loss_rows(prior+dp,dq,labels).mean();assert torch.isfinite(loss);loss.backward()
    for name,layer in m.named_modules():
     if isinstance(layer,torch.nn.Linear):grads[name]=max(grads.get(name,0.),float(sum(v.grad.square().sum() for v in layer.parameters()).sqrt()))
    torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();steps+=1;total+=float(loss.detach())*len(ids)
   m.eval();val=metrics(m);history.append(dict(epoch=epoch,train_loss=total/18424,**val));c.write(folder/'epochs.csv',history)
   if val['loss']<best['loss']-1e-6:best=val;best_epoch=epoch;state={k:v.detach().clone() for k,v in m.state_dict().items()}
   print(seed,arm,'epoch',epoch,'pooled_valCE',round(val['loss'],6),'best',best_epoch,flush=True)
  assert steps==2880;executed_changed=any(not torch.equal(v,initial[k]) for k,v in m.state_dict().items());assert executed_changed and all(v>0 for v in grads.values());final={k:v.detach().clone() for k,v in m.state_dict().items()};scaler={k:initial[k].tolist() for k in ['pair_mean','pair_std','query_mean','query_std']};m.load_state_dict(state);selected_changed=any(not torch.equal(state[k],initial[k]) for k in state)
  for k in scaler:assert torch.equal(m.state_dict()[k],initial[k]) and torch.equal(final[k],initial[k])
  metadata=dict(scaler=scaler,seed=seed,arm=arm,best_epoch=best_epoch,initial_checkpoint_sha256=entry['sha256'],plan_sha256=c.sha(c.OUT/'plan.json'),amendment_sha256=c.sha(c.OUT/'amendment1.json'),amendment2_sha256=c.sha(c.OUT/'amendment2.json'),training_inventory_sha256=c.sha(c.OUT/'training_data_manifest.json'))
  torch.save(dict(state_dict=state,epoch=best_epoch,checkpoint_role='validation_selected',**metadata),folder/'best.pt');torch.save(dict(state_dict=final,epoch=20,checkpoint_role='fixed_budget_final',**metadata),folder/'final.pt');summary=dict(seed=seed,arm=arm,parameters=1330,epochs_run=20,updates=steps,best_epoch=best_epoch,initial_tensor_state_sha256=statehash,initial_validation=first,best_validation=best,selected_weights_changed=selected_changed,optimizer_changed_weights=executed_changed,scaler_buffers_unchanged=True,max_layer_gradient_norms=grads,old_train_queries=len(old),natural_long_train_queries=len(natural),simulated_long_train_queries=len(sim),motion_jitter_train_queries=len(jitter),old_validation_queries=len(oldval),natural_long_validation_queries=len(natval),simulated_long_validation_queries=len(simval),motion_jitter_validation_queries=len(jitterval),orders=orders,checkpoint_sha256=c.sha(folder/'best.pt'),final_checkpoint_sha256=c.sha(folder/'final.pt'),seconds=time.time()-started);c.save(folder/'summary.json',summary);paired.append(summary);print('TRAIN COMPLETE',seed,arm,'best',best_epoch,flush=True)
 assert paired[0]['initial_tensor_state_sha256']==paired[1]['initial_tensor_state_sha256'] and paired[0]['initial_validation']==paired[1]['initial_validation'];c.save(c.OUT/'completion'/f'train_s{seed}.json',dict(seed=seed,paired_initialization_and_validation_exact=True,updates_each=2880,complete=True))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);a=p.parse_args();main(a.seed)
