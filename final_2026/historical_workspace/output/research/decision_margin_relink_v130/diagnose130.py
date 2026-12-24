"""Read-only V129 loss-path audit. No model update, no protected data."""
from pathlib import Path
import sys,json,pickle
import torch,numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'conflict_rivalry_relink_v129'));import common129 as prior
from model129 import load
from model95 import load as loadbase
from train129 import batch,objective
def main():
 p=prior.verify();rows=pickle.load(open(prior.OUT/'examples.pkl','rb'));seq='MOT17-05-FRCNN';r=next(x for x in rows if x['scene']==seq and x['view']=='extended' and (x['frame'],x['new_ID'])==(254,54));r=dict(r,row_index=0);j=r['candidate_IDs'].index(29);out=[];torch.set_num_threads(1)
 for seed in p['seeds']:
  m,_=load(prior.OUT/'models'/f's{seed}'/f'{seq}.pt');m.requires_grad_(True);base,_=loadbase(next(x['path'] for x in p['models'] if x['seed']==seed and x['scene']==seq));t=batch([r],base,None,{},p['biases'][str(seed)]);capture={};orig=m.forward
  def forward(x,s):z=orig(x,s);capture['risk']=z;return z
  m.forward=forward
  loss,parts=objective(m,t,(torch.empty(0,18),torch.empty(0,dtype=torch.int64)),[],p['biases'][str(seed)],False);z=capture['risk'];g=torch.autograd.grad(loss,z,retain_graph=True)[0];cg=torch.autograd.grad(loss,tuple(m.conflict.parameters()),allow_unused=True);pr=float(z.sigmoid()[0,j]);a=float(t['scores'][0,j]-t['no'][0]-p['biases'][str(seed)]);out.append(dict(seed=seed,query_supervised=r['supervised'],query_positive=r['positive'],known_negative_candidates=int(((r['labels']==0)&r['allowed']).sum()),unknown_candidates=int(((r['labels']<0)&r['allowed']).sum()),risk_probability=pr,base_advantage=a,penalty=4*pr,residual_advantage=a-4*pr,minimum_probability_to_reject=a/4,minimum_probability_for_margin025=(a+.25)/4,old_case_loss_parts=parts,old_dloss_drisk_logit=float(g[0,j]),auxiliary_conflict_head_has_candidate_loss_gradient=any(x is not None and bool((x!=0).any()) for x in cg)))
  assert all(x is None for x in cg)
 prior.save(OUT/'V129_loss_path_audit.json',dict(rows=out,no_weight_updates=True,scope='Scene05 diagnosis only; no case label enters its held-scene training fold.',findings=['Known negative in incomplete no-positive query has no queryCE/ranking pressure against no-match; generic risk BCE remains active.','Auxiliary source-conflict output is not directly in candidate risk head; its classifier weights receive no candidate-loss gradient. Shared source embedding can still transfer information.','Negative output bias initialized at-3 and30full-batch epochs mean only30optimizer updates; this suggests under-optimization but does not prove longer training is safe.']))
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
