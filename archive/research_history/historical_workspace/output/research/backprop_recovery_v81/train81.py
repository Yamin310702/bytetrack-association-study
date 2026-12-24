import bootstrap81 as b
import torch,numpy as np,pickle,json,argparse
from network81 import SafetyMLP,losses,assess

def data():
 p=b.verify();b.compatible_numpy();examples=pickle.load(open(p['data']['examples'],'rb'));labels={r['case']:r for r in json.load(open(p['data']['labels']))};assert len(examples)==len(labels)==861
 for r in examples:
  assert r['sequence'] in p['train_scenes'];assert (r['frame']<=p['train_boundaries'][r['sequence']])==(r['phase']=='train');assert r['phase'] in ['train','selection'];assert len(r['features'])==54 and np.isfinite(r['features']).all();lab=labels[r['case']];assert all(r[k]==lab[k] for k in ['sequence','frame','seed','phase'])
 split={phase:[(r,labels[r['case']]) for r in examples if r['phase']==phase and (labels[r['case']]['safe_label']>=0 or labels[r['case']]['risk_label']>=0)] for phase in ['train','selection']}
 x={phase:torch.tensor(np.stack([r['features'] for r,l in rr])) for phase,rr in split.items()};y={phase:torch.tensor([[l['safe_label'],l['risk_label']] for r,l in rr]) for phase,rr in split.items()}
 stats={phase:dict(labelled=len(rr),safe=int((y[phase][:,0]==1).sum()),unsafe=int((y[phase][:,0]==0).sum()),identity_risk=int((y[phase][:,1]==1).sum()),unknown_risk=int((y[phase][:,1]<0).sum())) for phase,rr in split.items()};b.save(b.OUT/'data_checks.json',dict(total=861,train_total=592,selection_total=269,split=stats,no_frame_overlap=True,feature_dimension=54,GT_not_in_feature_tensor=True,train_only_scaler=True,validation_previously_used=True));return split,x,y

def main(seed):
 p=b.verify();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed);split,x,y=data();mean=x['train'].mean(0).numpy();std=np.maximum(x['train'].std(0,unbiased=False).numpy(),.05);m=SafetyMLP(mean,std);assert sum(q.numel() for q in m.parameters())==2322;initial={k:v.clone() for k,v in m.state_dict().items()};opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);history=[];grads={};traces=[];updates=0;selected=None;diagnostic=None
 # Numeric check of autograd for final safe bias, without optimizer/selection influence.
 z=m(x['train']);obj,_=losses(z,y['train']);obj.backward();auto=float(m.net[-1].bias.grad[0]);eps=.001
 with torch.no_grad():
  m.net[-1].bias[0]+=eps;plus=float(losses(m(x['train']),y['train'])[0]);m.net[-1].bias[0]-=2*eps;minus=float(losses(m(x['train']),y['train'])[0]);m.net[-1].bias[0]+=eps
 numeric=(plus-minus)/(2*eps);assert abs(auto-numeric)<.002
 for ep in range(61):
  if ep:
   m.train();order=torch.randperm(len(x['train']),generator=torch.Generator().manual_seed(seed+10000*ep))
   for ix in order.split(64):
    before=m.net[-1].weight.detach().clone();opt.zero_grad(set_to_none=True);z=m(x['train'][ix]);loss,parts=losses(z,y['train'][ix]);assert torch.isfinite(loss);loss.backward()
    for name,q in m.named_parameters():assert q.grad is not None and torch.isfinite(q.grad).all();grads[name]=max(grads.get(name,0.),float(q.grad.norm()))
    norm=float(torch.nn.utils.clip_grad_norm_(m.parameters(),5.));opt.step();updates+=1
    if updates<=3:traces.append(dict(step=updates,epoch=ep,loss=float(loss.detach()),gradient_norm_before_clip=norm,output_weight_L2_update=float((m.net[-1].weight-before).norm()),batch_rows=len(ix)))
  train=assess(m,x['train'],y['train']);val=assess(m,x['selection'],y['selection']);history.append(dict(epoch=ep,train_objective=train['objective'],train_safe_BCE=train['safe_BCE'],train_risk_BCE=train['risk_BCE'],train_ranking=train['ranking'],**{'validation_'+k:v for k,v in val.items()}))
  if ep:
   state={k:v.detach().clone() for k,v in m.state_dict().items()}
   if diagnostic is None or val['objective']<diagnostic[1]['objective']:diagnostic=(ep,val,state)
   if val['eligible'] and (selected is None or val['objective']<selected[1]['objective']-1e-6):selected=(ep,val,state)
  if ep%10==0:print('TRAIN',seed,ep,'train',round(train['objective'],4),'val',val,'selected',selected[0] if selected else None,flush=True)
 folder=b.OUT/'models'/f's{seed}';folder.mkdir(parents=True,exist_ok=True)
 for name,record in [('diagnostic',diagnostic),('selected',selected)]:
  if record is None:continue
  ep,stat,state=record;torch.save(dict(state_dict=state,mean=mean,std=std,epoch=ep,seed=seed,diagnostic_only=name=='diagnostic',plan_sha256=b.sha(b.OUT/'plan.json')),folder/f'{name}.pt')
  m.load_state_dict(state)
  with torch.no_grad():scores=m(x['selection']).sigmoid().numpy()
  b.write(folder/f'{name}_predictions.csv',[dict(case=r['case'],data_seed=r['seed'],sequence=r['sequence'],frame=r['frame'],safe_label=l['safe_label'],risk_label=l['risk_label'],safe_score=float(s[0]),risk_score=float(s[1]),accepted=bool(s[0]>=.8 and s[1]<=.2)) for (r,l),s in zip(split['selection'],scores)])
 changed={name:float((diagnostic[2][name]-v).norm()) for name,v in initial.items() if name.startswith('net.')};assert all(v>0 for v in grads.values()) and all(v>0 for v in changed.values());b.write(folder/'epochs.csv',history);b.save(folder/'training_summary.json',dict(seed=seed,epochs=60,optimizer_steps=updates,parameters=2322,autograd_final_safe_bias=auto,finite_difference_final_safe_bias=numeric,gradient_max_L2=grads,diagnostic_parameter_L2_changes=changed,step_trace=traces,selected_epoch=selected[0] if selected else None,selected_validation=selected[1] if selected else None,diagnostic_epoch=diagnostic[0],diagnostic_validation=diagnostic[1],fallback_to_V71=selected is None,weights_actually_updated=True));b.verify()
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--seed',type=int,required=True);main(a.parse_args().seed)
