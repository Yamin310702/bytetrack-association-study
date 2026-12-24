import common as c
import torch,numpy as np,json,argparse,time,hashlib
from torch import nn
from net import Model
source=c.module('v59_original_training_helpers',c.V58/'train.py')
def main(seed):
 p=c.prepare();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);train=[r for r in p['records'] if r['partition']=='train'];val=[r for r in p['records'] if r['partition']=='validation'];tot=p['totals']['train'];pw=torch.tensor((tot['labelled_pairs']-tot['positive'])/tot['positive']);torch.manual_seed(seed);m=Model('det_only').train();initial={k:v.clone() for k,v in m.state_dict().items()};detector=[v for v in m.detector.parameters() if v.requires_grad];opt=torch.optim.AdamW([dict(params=detector,lr=p['det_lr']),dict(params=m.head_parameters(),lr=p['identity_lr'])],weight_decay=p['weight_decay']);history=[dict(epoch=0,**source.validate(m,val,pw))];orders=[];updates=0;started=time.monotonic();parity=False;grads={}
 for epoch in range(1,p['max_epochs']+1):
  g=torch.Generator().manual_seed(seed+epoch*10000);order=torch.randperm(len(train),generator=g).tolist();orders.append(order);totald=0.;totali=0.
  for index in order:
   opt.zero_grad(set_to_none=True);loss,det,ident,_=m.loss(source.batch(train[index]['path']),pw);assert torch.isfinite(loss);loss.backward();grads['detector']=max(grads.get('detector',0),source.norm(detector));grads['identity_head']=max(grads.get('identity_head',0),source.norm(m.head_parameters()));nn.utils.clip_grad_norm_([v for v in m.parameters() if v.requires_grad],10);opt.step();updates+=1;totald+=float(det.detach());totali+=float(ident.detach())
  stats=source.validate(m,val,pw);history.append(dict(epoch=epoch,train_detection=totald/len(train),train_identity=totali/len(train),**stats));c.write(c.OUT/'curves'/f's{seed}.csv',history)
  if epoch==2:
   path=c.V58/'results/models/det_only'/f's{seed}'/'final.pt';old=torch.load(path,map_location='cpu',weights_only=False);unequal=[k for k,v in m.state_dict().items() if not torch.equal(v,old['state_dict'][k])];assert not unequal,unequal;summary=json.loads(path.with_name('summary.json').read_text());assert summary['batch_order_sha256']==hashlib.sha256(json.dumps(orders).encode()).hexdigest();parity=True;c.save(c.OUT/'parity'/f's{seed}.json',dict(epoch2_all_state_tensors_exact=True,state_tensors=len(old['state_dict']),same_batch_order_sha256=True,old_checkpoint_sha256=c.sha(path),optimizer_reset_after_epoch2=False));print('EXACT EPOCH2 PARITY',seed,flush=True)
  if epoch in p['epochs']:
   assert epoch<=2 or parity;folder=c.OUT/'models'/f'e{epoch:02d}'/f's{seed}';folder.mkdir(parents=True,exist_ok=True);frozen_changes=[k for k,v in m.state_dict().items() if k.startswith('detector.') and not torch.equal(v,initial[k]) and (k not in dict(m.named_parameters()) or not dict(m.named_parameters())[k].requires_grad)];assert not frozen_changes
   torch.save(dict(state_dict=m.state_dict(),optimizer_state_dict=opt.state_dict(),arm='det_only',seed=seed,epoch=epoch,plan_sha256=c.sha(c.OUT/'plan.json')),folder/'final.pt');c.save(folder/'summary.json',dict(arm=f'e{epoch:02d}',seed=seed,epoch=epoch,updates=updates,final=stats,gradient_max=grads,frozen_parameters_buffers_unchanged=True,epoch2_parity=parity,optimizer_saved=True,sha256=c.sha(folder/'final.pt'),seconds=time.monotonic()-started))
  print('TRAIN',seed,epoch,stats,flush=True)
 assert parity and updates==792;c.save(c.OUT/f'training_s{seed}.json',dict(seed=seed,epochs=8,updates=updates,epoch2_exact=True,all_optimizer_states_saved=True,checkpoint_epochs=p['epochs']));print('TRAINING COMPLETE',seed,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
