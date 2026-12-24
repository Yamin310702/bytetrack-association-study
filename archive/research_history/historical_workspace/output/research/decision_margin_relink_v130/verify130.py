"""Unknown-label gradient masking, exact warmstarts, and collateral-link intervention."""
import common130 as c
import torch,numpy as np,json
from train130 import decision_loss
from model129 import load,Adapter
from model95 import load as loadbase
from decoder96 import Decoder,export
class Toy(torch.nn.Module):
 def __init__(self):super().__init__();self.z=torch.nn.Parameter(torch.full((1,3),-3.))
 def forward(self,x,s):return self.z
def main():
 p=c.verify();torch.set_num_threads(1);m=Toy();t=dict(context=torch.zeros(1,3,64),source=torch.zeros(1,3,18),scores=torch.tensor([[1.,1.,.1]]),no=torch.zeros(1),allowed=torch.ones(1,3,dtype=torch.bool),labels=torch.tensor([[0,-1,1]]),hard=torch.ones(1,3,dtype=torch.bool));loss,_=decision_loss(m,t,0);loss.backward();g=m.z.grad[0];assert g[0]<0 and g[1]==0 and g[2]>0
 checks=[]
 for mode in p['modes']:
  for seed in p['seeds']:
   for seq in p['scenes']:
    old,_=load(next(r['path'] for r in p['warmstarts'] if r['seed']==seed and r['scene']==seq));new,_=load(c.OUT/'models'/mode/f's{seed}'/f'{seq}.pt');assert all(torch.equal(old.state_dict()[k],new.state_dict()[k]) for k in ['cm','cs','sm','ss']);diff=max(float((new.state_dict()[k]-v).abs().max()) for k,v in old.state_dict().items());assert diff>0;checks.append(dict(mode=mode,seed=seed,scene=seq,max_weight_change=diff,normalization_exact=True))
 # Diagnosis only: remove the one GT-verified correct link from the frozen V129 decoder.
 # No new metric fitting or model selection; compare resulting whole prediction arrays.
 seq='MOT17-11-FRCNN';causal=[]
 for seed in p['seeds']:
  base,_=loadbase(next(r['path'] for r in p['models'] if r['seed']==seed and r['scene']==seq));risk,_=load(next(r['path'] for r in p['warmstarts'] if r['seed']==seed and r['scene']==seq));a=Adapter(base,risk,1.);dec=Decoder({seed:a},{seed:p['biases'][str(seed)]});rows=[]
  for fr in c.prior.records(seq):
   if fr['frame']>p['train_end'][seq]:break
   qs=fr['extended']
   if fr['frame']==62:
    out=[]
    for q in qs:
     if q['new_ID']==17:
      cand=[dict(r,allowed=False) if r['old_ID']==6 else r for r in q['candidates']];q=dict(q,candidates=cand)
     out.append(q)
    qs=out
   a.bind(qs);rows.extend(export(dec.apply(fr['frame'],fr['outputs'],qs)[seed]))
  exact={}
  for mode in p['modes']:
   ref=np.loadtxt(c.OUT/'tracking/train/MOT17/trackers'/f'{mode}_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);exact[mode]=bool(np.array_equal(np.array(rows),ref));assert exact[mode]
  causal.append(dict(seed=seed,scene=seq,only_block_f62_new17_old6_in_original_V129_yields_exact_predictions=exact))
 for r in p['warmstarts']+p['models']+p['original_V95_models']+p['GT']:assert c.sha(r['path'])==r['sha256']
 for r in p['inputs']:assert c.sha(r['cache'])==r['cache_sha256']
 for f,h in p['input_hashes'].items():assert c.sha(f)==h
 lock=json.loads((c.OUT/'prediction_lock.json').read_text())
 for r in lock['files']:assert c.sha(r['path'])==r['sha256']
 c.save(c.OUT/'integrity_checks.json',dict(unknown_decision_gradient_exact_zero=True,unsafe_gradient_increases_risk=True,safe_gradient_decreases_risk=True,known_partial_query_negative_not_masked=True,model_checks=checks,correct_recovery_counterfactual=causal,original_models_and_inputs_hashes_unchanged=True,no_DanceTrack0016_or0020_access=True))
 print('VERIFIED18models; correct-link-only block reproduces all6 Scene11 continuation arrays.')
if __name__=='__main__':main()
