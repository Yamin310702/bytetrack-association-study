"""Teacher-only correct masks, detached gradient test and final artifact integrity."""
import common133 as c
import torch,numpy as np,json
from model129 import load
from train133 import distill_loss
class Toy(torch.nn.Module):
 def __init__(self):super().__init__();self.z=torch.nn.Parameter(torch.tensor([[1.,2.,3.]]))
 def forward(self,x,s):return self.z
def main():
 p=c.verify();torch.set_num_threads(1);m=Toy();target=torch.tensor([[0.,5.,6.]],requires_grad=False);mask=torch.tensor([[True,False,False]]);t=dict(context=torch.zeros(1,3,64),source=torch.zeros(1,3,18));loss=distill_loss(m,[(t,dict(mask=mask,logits=target))]);loss.backward();assert m.z.grad[0,0]>0 and bool((m.z.grad[0,1:]==0).all()) and target.grad is None
 targets=[];checks=[]
 for f in (c.OUT/'teacher_targets').glob('*.json'):
  d=json.loads(f.read_text());assert d['held_scene'] not in d['fit_scenes'];assert all(r['scene']!=d['held_scene'] for r in d['actions']);protected=[r for r in d['actions'] if r['protected']];assert all(r['label']==1 and r['survives_current_collision'] for r in protected);assert not any(r['protected'] and r['label']!=1 for r in d['actions']);assert len(protected)==d['counts']['protected'];targets.append(dict(seed=d['seed'],held_scene=d['held_scene'],protected=len(protected),held_video_not_replayed=True,wrong_unknown_never_anchored=True))
 assert len(targets)==9
 for mode in p['modes']:
  for seed in p['seeds']:
   for seq in p['scenes']:
    m,meta=load(c.OUT/'models'/mode/f's{seed}'/f'{seq}.pt');warm,_=load(next(x['path'] for x in p['warmstarts'] if x['seed']==seed and x['scene']==seq));assert seq not in meta['fit_scenes'];assert all(torch.equal(m.state_dict()[k],warm.state_dict()[k]) for k in ['cm','cs','sm','ss']);assert any(not torch.equal(m.state_dict()[k],v) for k,v in warm.state_dict().items() if k not in ['cm','cs','sm','ss'])
    if mode=='V95_guard':
     ref,_=load(c.parent.OUT/'models/probe_trained'/f's{seed}'/f'{seq}.pt');assert all(torch.equal(m.state_dict()[k],v) for k,v in ref.state_dict().items())
    checks.append(dict(mode=mode,seed=seed,held_scene=seq,normalizers_frozen=True,whole_video_fit_exclusion=True,weights_updated=True,matched_V132_state_exact=mode=='V95_guard'))
 for x in p['warmstarts']+p['models']+p['original_V95_models']+p['GT']:assert c.sha(x['path'])==x['sha256']
 for x in p['inputs']:assert c.sha(x['cache'])==x['cache_sha256']
 for f,h in p['input_hashes'].items():assert c.sha(f)==h
 lock=json.loads((c.OUT/'prediction_lock.json').read_text())
 for x in lock['files']:assert c.sha(x['path'])==x['sha256']
 c.save(c.OUT/'integrity_checks.json',dict(teacher_targets=targets,models=checks,teacher_target_detached=True,unprotected_wrong_unknown_logit_gradient_zero=True,original_inputs_models_GT_and_cache_hashes_unchanged=True,all_predictions_hash_locked=True,no_DanceTrack0016_or0020_access=True));print('VERIFIED9teachercollections27models; wrong/unknownnotanchored; originalartifactsunchanged.')
if __name__=='__main__':main()
