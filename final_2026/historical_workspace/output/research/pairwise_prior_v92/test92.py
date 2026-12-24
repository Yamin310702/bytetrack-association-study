import common92 as c
import torch,numpy as np,pickle,json
from loss92 import ranking,targets
from net90 import tensors,bounded_increment

def main():
 p=c.verify();torch.set_num_threads(1);prior=torch.tensor([[6.,5.,4.,0.,0.,0.,0.,0.]]);z=torch.tensor([[4.,4.2,0.,0.,0.,0.,0.,0.]],requires_grad=True);valid=torch.tensor([[True,True,False,False,False,False,False,False]]);x=dict(base_reward=prior,allowed=valid,candidate_mask=valid);t=dict(protect=torch.tensor([[True,False,False,False,False,False,False,False]]),y=torch.tensor([[1,-1,0,-1,-1,-1,-1,-1]]));loss,mask,pg,zg=ranking(dict(scores=z),x,t);assert abs(float(loss)-1.44)<1e-5 and mask.sum()==1;loss.backward();assert z.grad[0,0]<0 and z.grad[0,1]>0 and not z.grad[0,2:].any();t['y'][0,1]=1;assert ranking(dict(scores=z),x,t)[1].sum()==0;t['y'][0,1]=0;x['base_reward'][0,:2]=torch.tensor([5.,6.]);assert float(ranking(dict(scores=prior-2),x,t)[0])==0 # Equal residual preserves even a negative prior row margin.
 rows=pickle.load(open(p['examples_path'],'rb'));stats={}
 for phase in ['train','selection']:
  rr=[r for r in rows if r['phase']==phase];xx=tensors(rr);tt=targets(rr);_,ma,_,_=ranking(dict(scores=xx['base_reward']),xx,tt);assert ((tt['y']==1)&xx['allowed']&(xx['base_reward']>0))[tt['protect']].all();assert (tt['protect'].sum(1)<=1).all()
  for r in rr:
   seq,f,stage,tid=r['case'].split(':');f=int(f);assert seq in p['scenes'] and f<=p['prefix_end'][seq];assert (f<=p['train_end'][seq])==(phase=='train')
  stats[phase]=dict(groups=len(rr),protected_edges=int(tt['protect'].sum()),rank_pairs=int(ma.sum()),known_negative_rivals=int((ma&(tt['y']==0)[:,None,:]).sum()),unknown_rivals=int((ma&(tt['y']<0)[:,None,:]).sum()))
 raw=torch.tensor([-1e6,1e6,1e6,-1e6]);pr=torch.tensor([1.,-1.,0.,-2.]);final=pr+bounded_increment(pr,raw,p['scale'],.75);assert torch.equal(pr.sign(),final.sign())
 c.save(c.OUT/'test_checks.json',dict(pairwise_reversal_has_correct_gradient=True,padding_excluded=True,same_person_positive_rivals_excluded=True,unknown_rivals_not_relabelled_as_negative=True,global_assignment_negative_prior_margin_not_forced_to_positive=True,bounded_sign_preserved=True,phase_and_prefix_checks=True,dataset=stats));print(json.dumps(stats,indent=2))
if __name__=='__main__':main()
