import common137 as c
import numpy as np,torch,json,pickle,time,sys
from model135 import Separated
from model137 import load
from model129 import load as loadwarm
from model95 import load as loadbase
from train135 import makebatch,person_loss
from train129 import objective
from train130 import decision_loss
def save_model(m,norm,p,mode,seed,held,fit_scenes):
 path=c.OUT/'models'/mode/f's{seed}'/f'{held}.pt';path.parent.mkdir(exist_ok=True,parents=True);torch.save(dict(norm=norm,state_dict=m.state_dict(),mode=mode,seed=seed,held_scene=held,fit_scenes=fit_scenes,epoch=60,checkpoint_fixed_before_training=True),path);return str(path),c.sha(path)
def main(stage):
 p=c.verify();assert stage in ['step1','step3'];assert not (c.OUT/f'{stage}_training_started.json').exists()
 for f,h in p['input_hashes'].items():assert c.sha(f)==h
 if stage=='step3':assert (c.OUT/'stage2_evaluation_complete.json').exists() and (c.OUT/'step1_training_complete.json').exists()
 c.save(c.OUT/f'{stage}_training_started.json',dict(backprop=True,updates_fixed60=True));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 rows=pickle.load(open(c.parent.OUT/'natural_examples.pkl','rb'));probes=pickle.load(open(c.parent.OUT/'augmented_examples.pkl','rb'));aux=pickle.load(open(c.data.OUT/'source_aux.pkl','rb'));temporals=pickle.load(open(c.data.OUT/'temporal_rivals.pkl','rb'));hist=[];checks=[];clock=time.perf_counter()
 for seed in p['seeds']:
  for held in p['scenes']:
   base,_=loadbase(next(r['path'] for r in p['models'] if r['seed']==seed and r['scene']==held));warm,meta=loadwarm(next(r['path'] for r in p['warmstarts'] if r['seed']==seed and r['scene']==held));teacher=json.loads((c.parent.parent.OUT/'teacher_targets'/f's{seed}_{held}.json').read_text());assert held not in teacher['fit_scenes'];actions={(a['scene'],a['frame'],a['new_ID']):a['old_ID'] for a in teacher['actions'] if a['protected']};assert all(a['label']==1 for a in teacher['actions'] if a['protected'])
   fit=[r for r in rows if r['view']=='extended' and r['scene']!=held];val=[r for r in rows if r['view']=='extended' and r['scene']==held and r['frame']<=p['train_end'][held]];pf=[r for r in probes if r['scene']!=held];af=[r for r in aux if r['scene']!=held];av=[r for r in aux if r['scene']==held and r['frame']<=p['train_end'][held]];tf=[r for r in temporals if r['scene']!=held];tv=[r for r in temporals if r['scene']==held];fit_scenes=sorted({r['scene'] for r in fit});assert held not in {r['scene'] for r in fit+pf+af+tf}
   aa=makebatch(fit,base,actions,p['biases'][str(seed)]);bb=makebatch(val,base,{},p['biases'][str(seed)]);pp=makebatch(pf,base,{},p['biases'][str(seed)]);ax=(torch.tensor(np.array([r['source'] for r in af],np.float32)),torch.tensor([r['label'] for r in af]));bx=(torch.tensor(np.array([r['source'] for r in av],np.float32).reshape(-1,18)),torch.tensor([r['label'] for r in av]));original={k:v.clone() for k,v in warm.state_dict().items()};basestate={k:v.clone() for k,v in base.state_dict().items()}
   with torch.no_grad():target=warm(aa['context'],aa['source']);target_adv=aa['scores']-aa['no'][:,None]-p['biases'][str(seed)]-4*target.sigmoid();keep=aa['allowed']&(aa['labels']==1)&(target_adv>0);assert keep.any();protect=aa['protect'];assert int(protect.sum())==len(actions)
   modes=['frozen_person'] if stage=='step1' else ['continuity_refit','margin_protected']
   initial_stage1=None
   if stage=='step3':initial_stage1,meta1=load(c.OUT/'models/frozen_person'/f's{seed}'/f'{held}.pt');personstate={k:v.clone() for k,v in initial_stage1.person.state_dict().items()}
   for mode in modes:
    torch.manual_seed(seed);m=Separated(meta['norm'],True);missing=m.load_state_dict(original,strict=False);assert all(k.startswith('person.') for k in missing.missing_keys) and not missing.unexpected_keys
    if stage=='step1':
     m.requires_grad_(False);m.person.requires_grad_(True)
     with torch.no_grad():assert torch.equal(m(aa['context'],aa['source']),target)
     person_init={k:v.clone() for k,v in m.person.state_dict().items()}
    else:m.load_state_dict(initial_stage1.state_dict());m.requires_grad_(True);m.person.requires_grad_(False)
    trained=[x for x in m.parameters() if x.requires_grad];ntrain=sum(x.numel() for x in trained);assert ntrain==(1057 if stage=='step1' else 2226);opt=torch.optim.AdamW(trained,lr=.001,weight_decay=.0001);maxgn=0.
    for ep in range(1,61):
     m.train();opt.zero_grad(set_to_none=True)
     if stage=='step1':identity=.5*(person_loss(m,aa)+person_loss(m,pp));loss=identity;anchor=identity*0;margin=identity*0;old=identity*0
     else:
      old,_=objective(m,aa,ax,tf,p['biases'][str(seed)],True);dl,_=decision_loss(m,aa,p['biases'][str(seed)]);z=m(aa['context'],aa['source']);anchor=(z[protect]-target[protect]).square().mean();adv=aa['scores']-aa['no'][:,None]-p['biases'][str(seed)]-4*z.sigmoid();margin=torch.relu(target_adv[keep]-adv[keep]).mean();identity=z.sum()*0;loss=old+dl+5*anchor+(margin if mode=='margin_protected' else 0)
     assert torch.isfinite(loss);loss.backward()
     if stage=='step1':assert all(x.grad is None for name,x in m.named_parameters() if not name.startswith('person.'))
     else:assert all(x.grad is None for x in m.person.parameters())
     gn=float(torch.nn.utils.clip_grad_norm_(trained,5));assert np.isfinite(gn);maxgn=max(maxgn,gn);opt.step();m.eval()
     with torch.no_grad():
      if stage=='step1':vl=person_loss(m,bb)
      else:vo,_=objective(m,bb,bx,tv,p['biases'][str(seed)],False);vd,_=decision_loss(m,bb,p['biases'][str(seed)]);vl=vo+vd
     assert torch.isfinite(vl);hist.append(dict(stage=stage,mode=mode,seed=seed,held_scene=held,update=ep,training_loss=float(loss.detach()),identity_loss=float(identity.detach()),margin_loss=float(margin.detach()),teacher_logit_mse=float(anchor.detach()),validation_loss=float(vl),gradient_norm=gn))
     if stage=='step1':assert all(torch.equal(m.state_dict()[k],v) for k,v in original.items())
    assert maxgn>0 and all(torch.equal(base.state_dict()[k],v) for k,v in basestate.items());assert all(torch.equal(warm.state_dict()[k],v) for k,v in original.items());assert all(torch.equal(m.state_dict()[k],original[k]) for k in ['cm','cs','sm','ss'])
    if stage=='step1':assert any(not torch.equal(m.person.state_dict()[k],v) for k,v in person_init.items())
    else:assert all(torch.equal(m.person.state_dict()[k],v) for k,v in personstate.items());assert any(not torch.equal(m.state_dict()[k],v) for k,v in original.items() if k not in ['cm','cs','sm','ss'])
    with torch.no_grad():adv=aa['scores']-aa['no'][:,None]-p['biases'][str(seed)]-4*m(aa['context'],aa['source']).sigmoid();violation=target_adv[keep]-adv[keep]
    path,h=save_model(m,meta['norm'],p,mode,seed,held,fit_scenes);checks.append(dict(stage=stage,mode=mode,seed=seed,held_scene=held,fit_scenes=fit_scenes,whole_held_video_excluded=True,updates=60,trainable_parameters=ntrain,continuity_frozen=stage=='step1',identity_frozen=stage=='step3',base_and_norms_unchanged=True,verified_keep_edges=int(keep.sum()),teacher_actions_protected=int(protect.sum()),fit_keep_violations=int((violation>1e-7).sum()),fit_mean_keep_violation=float(torch.relu(violation).mean()),model=path,sha256=h));c.write(c.OUT/f'{stage}_training_history.csv',hist);c.save(c.OUT/f'{stage}_training_partial.json',dict(checks=checks));print('TRAIN',mode,seed,held,'loss',round(float(loss.detach()),4),'keepviolations',int((violation>1e-7).sum()),flush=True)
 c.save(c.OUT/f'{stage}_training_complete.json',dict(checks=checks,models=len(checks),backprop=True,seconds=time.perf_counter()-clock,fixed_checkpoint60=True,no_validation_selection=True))
if __name__=='__main__':main(sys.argv[1])
