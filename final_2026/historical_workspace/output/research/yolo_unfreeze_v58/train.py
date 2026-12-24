import common as c
import torch,numpy as np,argparse,json,time,hashlib
from torch import nn
from functools import lru_cache
from net import Model
@lru_cache(maxsize=160)
def batch(path):
 with np.load(path) as z:b={k:torch.from_numpy(z[k].copy()).float() for k in ['img','batch_idx','cls','bboxes','source_boxes','candidate_boxes','labels']}
 b['img']/=255;return b
def validate(m,records,pw):
 m.eval();d=0.;i=0.;n=0;ok=0
 with torch.no_grad():
  for r in records:
   b=batch(r['path']);_,det,identity,logits=m.loss(b,pw);d+=float(det);i+=float(identity)*len(b['labels']);n+=len(b['labels']);ok+=int(((logits>=0)==b['labels'].bool()).sum())
 m.train();return dict(detection_loss=d/len(records),identity_BCE=i/n,identity_accuracy=ok/n,identity_pairs=n)
def norm(params):
 a=[v.grad.square().sum() for v in params if v.grad is not None];return float(torch.stack(a).sum().sqrt()) if a else 0.
def main(seed):
 p=c.prepare();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);train=[r for r in p['records'] if r['partition']=='train'];val=[r for r in p['records'] if r['partition']=='validation'];tot=p['totals']['train'];pw=torch.tensor((tot['labelled_pairs']-tot['positive'])/tot['positive']);initial_detector=None;initial_head=None
 for arm in p['arms']:
  torch.manual_seed(seed);m=Model(arm).train();initial={k:v.detach().clone() for k,v in m.state_dict().items()};dg={k:v for k,v in initial.items() if k.startswith('detector.')};hg={k:v for k,v in initial.items() if k.startswith('identity_')}
  if initial_detector is None:initial_detector=dg;initial_head=hg
  else:assert all(torch.equal(v,initial_detector[k]) for k,v in dg.items()) and all(torch.equal(v,initial_head[k]) for k,v in hg.items())
  detector=[v for v in m.detector.parameters() if v.requires_grad];opt=torch.optim.AdamW([dict(params=detector,lr=p['det_lr']),dict(params=m.head_parameters(),lr=p['identity_lr'])],weight_decay=p['weight_decay']);history=[dict(epoch=0,**validate(m,val,pw))];orders=[];updates=0;grads={};folder=c.OUT/'models'/arm/f's{seed}';folder.mkdir(parents=True,exist_ok=True);started=time.monotonic()
  for epoch in range(1,p['epochs']+1):
   g=torch.Generator().manual_seed(seed+epoch*10000);order=torch.randperm(len(train),generator=g).tolist();orders.append(order);totald=0.;totali=0.
   for index in order:
    opt.zero_grad(set_to_none=True);loss,det,ident,_=m.loss(batch(train[index]['path']),pw);assert torch.isfinite(loss);loss.backward();grads['detector']=max(grads.get('detector',0),norm(detector));grads['identity_head']=max(grads.get('identity_head',0),norm(m.head_parameters()));nn.utils.clip_grad_norm_([v for v in m.parameters() if v.requires_grad],10);opt.step();updates+=1;totald+=float(det.detach());totali+=float(ident.detach())
   stats=validate(m,val,pw);history.append(dict(epoch=epoch,train_detection=totald/len(train),train_identity=totali/len(train),**stats));print('TRAIN',seed,arm,epoch,stats,flush=True)
  changed=[];frozen_changed=[];params=dict(m.named_parameters())
  for k,v in m.state_dict().items():
   if not torch.equal(v,initial[k]):
    changed.append(k)
    if k.startswith('detector.') and (k not in params or not params[k].requires_grad):frozen_changed.append(k)
  assert not frozen_changed;assert any(k.startswith('identity_') for k in changed)
  if arm=='frozen':assert not any(k.startswith('detector.') for k in changed)
  else:assert any(k.startswith('detector.') for k in changed) and grads['detector']>0
  gradient_audit={}
  m.eval()
  for source in ['detection','identity']:
   opt.zero_grad(set_to_none=True);_,d,i,_=m.loss(batch(train[0]['path']),pw);x=d if source=='detection' else i
   if x.requires_grad:x.backward()
   gradient_audit[source]={str(k):norm(m.detector.model[k].parameters()) for k in [0,15,18,21,22]};gradient_audit[source]['identity_head']=norm(m.head_parameters())
  if arm=='det_identity':assert gradient_audit['identity']['15']>0
  else:assert gradient_audit['identity']['15']==0
  assert gradient_audit['identity']['0']==0
  c.write(folder/'epochs.csv',history);torch.save(dict(state_dict=m.state_dict(),arm=arm,seed=seed,epoch=p['epochs'],plan_sha256=c.sha(c.OUT/'plan.json')),folder/'final.pt');c.save(folder/'summary.json',dict(arm=arm,seed=seed,epochs=p['epochs'],updates=updates,initial=history[0],final=history[-1],detector_trainable_parameters=sum(v.numel() for v in detector),identity_parameters=sum(v.numel() for v in m.head_parameters()),optimizer_changed_keys=changed,frozen_detector_parameters_or_buffers_changed=frozen_changed,gradient_max=grads,loss_specific_gradient_audit=gradient_audit,batch_order_sha256=hashlib.sha256(json.dumps(orders).encode()).hexdigest(),sha256=c.sha(folder/'final.pt'),seconds=time.monotonic()-started));print('COMPLETE',seed,arm,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
