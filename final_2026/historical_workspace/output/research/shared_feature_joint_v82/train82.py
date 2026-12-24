import bootstrap82 as b
import torch,numpy as np,json,time
from model82 import JointMotion
import data82 as data

def norm(parameters):return sum(float(x.grad.square().sum()) for x in parameters if x.grad is not None)**.5

def validate(m,rows):
 m.eval();det=motion=err=zero=0.;n=0
 with torch.no_grad():
  for r in rows:
   x=data.batch(r);out=m(x['img'],x['previous_boxes'],x['dt_seconds']);_,d,l,_=m.losses(x,out);det+=float(d);motion+=float(l);err+=float((out['displacement']-x['target_displacement']).square().sum());zero+=float(x['target_displacement'].square().sum());n+=len(x['target_displacement'])
 m.train();return dict(validation_detection=det/len(rows),validation_motion=motion/len(rows),motion_endpoint_RMSE=(err/n)**.5,zero_motion_RMSE=(zero/n)**.5,objects=n)

def main():
 p=b.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);rows=json.loads((b.OUT/'data_manifest.json').read_text());train=[r for r in rows if r['phase']=='train'];val=[r for r in rows if r['phase']=='validation'];initial_reference=None;orders_reference=None
 for arm in p['arms']:
  started=time.monotonic();torch.manual_seed(p['seed']);m=JointMotion(arm).train();initial={k:v.clone() for k,v in m.state_dict().items()};params=dict(m.named_parameters());trainable={k for k,v in params.items() if v.requires_grad}
  if initial_reference is None:initial_reference=initial
  else:assert all(torch.equal(v,initial_reference[k]) for k,v in initial.items())
  detpars=[v for v in m.detector.parameters() if v.requires_grad];head=m.head_parameters();groups=[dict(params=head,lr=p['lr_motion'])]+([dict(params=detpars,lr=p['lr_YOLO'])] if detpars else []);opt=torch.optim.AdamW(groups,weight_decay=p['weight_decay']);history=[dict(epoch=0,**validate(m,val))];orders=[];gradmax={};probe=None;updates=0;outside=0
  for epoch in range(1,3):
   order=torch.randperm(len(train),generator=torch.Generator().manual_seed(p['seed']+10000*epoch)).tolist();orders.append(order);dd=ll=0.
   for j,ix in enumerate(order):
    x=data.batch(train[ix]);opt.zero_grad(set_to_none=True);out=m(x['img'],x['previous_boxes'],x['dt_seconds']);loss,d,l,_=m.losses(x,out);assert torch.isfinite(loss);loss.backward()
    for i in p['trainable_YOLO_layers']:gradmax[str(i)]=max(gradmax.get(str(i),0.),norm(m.detector.model[i].parameters()))
    gradmax['motion_head']=max(gradmax.get('motion_head',0.),norm(head));torch.nn.utils.clip_grad_norm_([q for q in m.parameters() if q.requires_grad],10);opt.step();updates+=1;dd+=float(d.detach());ll+=float(l.detach());outside+=int((x['target_displacement'].abs()>2).any(1).sum())
    # Motion-only gradient audit after first genuine head optimizer update.
    if probe is None:
     opt.zero_grad(set_to_none=True);o=m(x['img'],x['previous_boxes'],x['dt_seconds']);motion=torch.nn.functional.smooth_l1_loss(o['displacement'],x['target_displacement']);motion.backward();probe={str(i):norm(m.detector.model[i].parameters()) for i in p['trainable_YOLO_layers']};probe['motion_head']=norm(head)
     if arm=='joint_motion':assert probe['9']>0 and probe['15']>0 and probe['22']==0
     else:assert all(probe[str(i)]==0 for i in p['trainable_YOLO_layers'])
     assert probe['motion_head']>0
   stats=validate(m,val);history.append(dict(epoch=epoch,train_detection=dd/len(train),train_motion=ll/len(train),**stats));print('TRAIN',arm,epoch,stats,flush=True)
  if orders_reference is None:orders_reference=orders
  else:assert orders==orders_reference
  changed=[k for k,v in m.state_dict().items() if not torch.equal(v,initial[k])];frozenchanged=[k for k in changed if k not in trainable];assert not frozenchanged
  if arm=='frozen_motion':assert not any(k.startswith('detector.') for k in changed)
  else:assert all(gradmax[str(i)]>0 for i in p['trainable_YOLO_layers']) and any(k.startswith('detector.model.9.') for k in changed)
  folder=b.OUT/'models'/arm;folder.mkdir(parents=True,exist_ok=True);torch.save(dict(state_dict=m.state_dict(),optimizer_state_dict=opt.state_dict(),arm=arm,epoch=2,seed=p['seed'],plan_sha256=b.sha(b.OUT/'plan.json')),folder/'final.pt');b.write(folder/'epochs.csv',history);b.save(folder/'summary.json',dict(arm=arm,epochs=2,updates=updates,initial_state_matched=True,batch_orders_matched=True,trainable_YOLO_layers=p['trainable_YOLO_layers'] if arm=='joint_motion' else [],trainable_parameters=sum(q.numel() for q in m.parameters() if q.requires_grad),motion_head_parameters=sum(q.numel() for q in head),total_loss_gradient_max=gradmax,motion_only_gradient=probe,changed_state_tensors=len(changed),changed_YOLO_tensors=sum(k.startswith('detector.') for k in changed),all_frozen_parameters_buffers_unchanged=True,target_out_of_range_occurrences_across_epochs=outside,final_validation=stats,seconds=time.monotonic()-started,checkpoint_sha256=b.sha(folder/'final.pt')));b.verify()
if __name__=='__main__':main()
