import common135 as c
import torch,numpy as np,pickle,json,time
from model135 import Separated
from model129 import load as loadwarm
from model95 import load as loadbase
from train129 import batch,objective,balanced_bce
from train130 import decision_loss
def makebatch(rows,base,actions,bias):
 t=batch(rows,base,None,actions,bias);y=np.full(t['allowed'].shape,-1,np.int64)
 for i,r in enumerate(rows):y[i,:len(r['identity_labels'])]=r['identity_labels']
 t['identity_labels']=torch.tensor(y);return t
def person_loss(m,t):
 z=m.identity_logit(t['context']);known=t['allowed']&(t['identity_labels']>=0);return balanced_bce(z,t['identity_labels'],known)
def main():
 p=c.verify();assert not (c.OUT/'training_started.json').exists();d=json.loads((c.OUT/'data_lock.json').read_text())
 for f,h in d['files'].items():assert c.sha(c.OUT/f)==h
 c.save(c.OUT/'training_started.json',dict(actual_backprop=True,fixed_update60=True));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 rows=pickle.load(open(c.OUT/'natural_examples.pkl','rb'));probes=pickle.load(open(c.OUT/'augmented_examples.pkl','rb'));aux=pickle.load(open(c.data.OUT/'source_aux.pkl','rb'));temporal=pickle.load(open(c.data.OUT/'temporal_rivals.pkl','rb'));hist=[];checks=[];clock=time.perf_counter()
 for seed in p['seeds']:
  for held in p['scenes']:
   base,_=loadbase(next(r['path'] for r in p['models'] if r['seed']==seed and r['scene']==held));warm,meta=loadwarm(next(r['path'] for r in p['warmstarts'] if r['seed']==seed and r['scene']==held));teacher=json.loads((c.parent.OUT/'teacher_targets'/f's{seed}_{held}.json').read_text());assert held not in teacher['fit_scenes'];actions={(a['scene'],a['frame'],a['new_ID']):a['old_ID'] for a in teacher['actions'] if a['protected']};assert all(a['label']==1 for a in teacher['actions'] if a['protected'])
   fit=[r for r in rows if r['view']=='extended' and r['scene']!=held];val=[r for r in rows if r['view']=='extended' and r['scene']==held and r['frame']<=p['train_end'][held]];pf=[r for r in probes if r['scene']!=held];af=[r for r in aux if r['scene']!=held];av=[r for r in aux if r['scene']==held and r['frame']<=p['train_end'][held]];tf=[r for r in temporal if r['scene']!=held];tv=[r for r in temporal if r['scene']==held];assert held not in {r['scene'] for r in fit+pf+af+tf}
   aa=makebatch(fit,base,actions,p['biases'][str(seed)]);bb=makebatch(val,base,{},p['biases'][str(seed)]);pp=makebatch(pf,base,{},p['biases'][str(seed)]);ax=(torch.tensor(np.array([r['source'] for r in af],np.float32)),torch.tensor([r['label'] for r in af]));bx=(torch.tensor(np.array([r['source'] for r in av],np.float32).reshape(-1,18)),torch.tensor([r['label'] for r in av]));original={k:v.clone() for k,v in warm.state_dict().items()};basestate={k:v.clone() for k,v in base.state_dict().items()}
   with torch.no_grad():target=warm(aa['context'],aa['source']).detach();mask=aa['protect'];assert mask.any() and int(mask.sum())==len(actions)
   for mode in p['modes']:
    torch.manual_seed(seed);m=Separated(meta['norm'],mode=='split_targets');missing=m.load_state_dict(original,strict=False);assert all(k.startswith('person.') for k in missing.missing_keys) and not missing.unexpected_keys;m.requires_grad_(True)
    if mode=='continuity_only':m.person.requires_grad_(False)
    with torch.no_grad():assert torch.equal(m(aa['context'],aa['source']),target)
    if mode=='split_targets':
     action=m(aa['context'],aa['source']).sum();gg=torch.autograd.grad(action,list(m.person.parameters()),allow_unused=True);assert all(g is None for g in gg)
     identity=person_loss(m,aa);gg=torch.autograd.grad(identity,list(m.person.parameters()),allow_unused=True);assert sum(float(g.abs().sum()) for g in gg if g is not None)>0
    opt=torch.optim.AdamW([x for x in m.parameters() if x.requires_grad],lr=.001,weight_decay=.0001);maxgn=0.;pinit={k:v.clone() for k,v in m.person.state_dict().items()}
    for ep in range(1,61):
     m.train();opt.zero_grad(set_to_none=True);old,parts=objective(m,aa,ax,tf,p['biases'][str(seed)],True);decision,_=decision_loss(m,aa,p['biases'][str(seed)]);z=m(aa['context'],aa['source']);anchor=(z[mask]-target[mask]).square().mean();identity=.5*(person_loss(m,aa)+person_loss(m,pp)) if mode=='split_targets' else z.sum()*0;loss=old+decision+5*anchor+identity
     assert torch.isfinite(loss);loss.backward();gn=float(torch.nn.utils.clip_grad_norm_([x for x in m.parameters() if x.requires_grad],5));assert np.isfinite(gn);maxgn=max(maxgn,gn);opt.step();m.eval()
     with torch.no_grad():vo,_=objective(m,bb,bx,tv,p['biases'][str(seed)],False);vd,_=decision_loss(m,bb,p['biases'][str(seed)]);vl=vo+vd;vi=person_loss(m,bb) if mode=='split_targets' else vl*0
     assert torch.isfinite(vl);hist.append(dict(mode=mode,seed=seed,held_scene=held,update=ep,training_loss=float(loss.detach()),identity_loss=float(identity.detach()),teacher_logit_mse=float(anchor.detach()),continuity_loss=float((old+decision).detach()),validation_continuity_loss=float(vl),validation_identity_loss=float(vi),gradient_norm=gn))
    assert maxgn>0;assert all(torch.equal(m.state_dict()[k],original[k]) for k in ['cm','cs','sm','ss']);assert all(torch.equal(base.state_dict()[k],v) for k,v in basestate.items());assert all(torch.equal(warm.state_dict()[k],v) for k,v in original.items());assert any(not torch.equal(m.state_dict()[k],v) for k,v in original.items() if k not in ['cm','cs','sm','ss'])
    person_changed=any(not torch.equal(m.person.state_dict()[k],v) for k,v in pinit.items());assert person_changed==(mode=='split_targets');ntrain=sum(x.numel() for x in m.parameters() if x.requires_grad);assert ntrain==(3283 if mode=='split_targets' else 2226)
    path=c.OUT/'models'/mode/f's{seed}'/f'{held}.pt';path.parent.mkdir(exist_ok=True,parents=True);torch.save(dict(norm=meta['norm'],state_dict=m.state_dict(),mode=mode,seed=seed,held_scene=held,fit_scenes=sorted({r['scene'] for r in fit}),epoch=60,fixed_before_training=True),path)
    checks.append(dict(mode=mode,seed=seed,held_scene=held,fit_scenes=sorted({r['scene'] for r in fit}),whole_held_video_excluded=True,teacher_verified_correct_only=True,identity_receives_no_prior_action_gradient=True,identity_head_changed=person_changed,warmstart_outputs_exact=True,normalizers_and_base_unchanged=True,trainable_parameters=ntrain,updates=60,model=str(path),sha256=c.sha(path)));c.write(c.OUT/'training_history.csv',hist);c.save(c.OUT/'training_partial.json',dict(checks=checks));print('TRAIN',mode,seed,held,'loss',round(float(loss.detach()),4),'identity',round(float(identity.detach()),4),'val',round(float(vl),4),flush=True)
 c.save(c.OUT/'training_complete.json',dict(checks=checks,actual_backprop=True,models=len(checks),seconds=time.perf_counter()-clock,checkpoint='fixed60-no-validation-selection',before_tracking_metrics=True))
if __name__=='__main__':main()
