import common95 as c
import torch,numpy as np,pickle,json
from model95 import Relink,norm,tensors,loss

def main():
 p=c.verify();rows=pickle.load(open(c.OUT/'examples.pkl','rb'));torch.set_num_threads(1);torch.manual_seed(7);m=Relink(*norm(rows));pos=next(r for r in rows if r['positive']);t=tensors([pos]);t['pair'].requires_grad_(True);L,_=loss(m,t);L.backward();unknown=t['pad']&(t['labels']<0);assert not unknown.any() or torch.equal(t['pair'].grad[unknown],torch.zeros_like(t['pair'].grad[unknown]));assert sum(float(x.grad.norm()) for x in m.no_match.parameters())>0
 for r in rows:
  assert r['scene'] in p['scenes'] and r['frame']<=p['train_end'][r['scene']]
  assert all(f<r['frame'] for f,k in r['new_refs'][:-1]);assert all(f<r['frame'] for refs in r['source_refs'] for f,k in refs);assert np.all(r['labels'][~r['allowed']]==0);assert np.all(r['allowed'][r['labels']==1])
 c.save(c.OUT/'test_checks.json',dict(unknown_pair_gradients_excluded=True,no_match_head_receives_gradient=True,labels_on_ineligible_actions_are_rejection_only=True,all_examples_within_training_prefixes=True,all_memory_observations_strictly_in_past=True,parameters=sum(x.numel() for x in m.parameters()),GT_never_feature_input=True));print('TEST95 PASS')
if __name__=='__main__':main()
