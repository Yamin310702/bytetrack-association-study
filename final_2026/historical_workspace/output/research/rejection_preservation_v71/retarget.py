"""Correction before ANY optimizer update: each student must use its own seed's teacher.
Pooled contexts are valid; targets copied from other seeds' teachers are not.
Original plan, source code, and mined data stay archived unchanged.
"""
import common as c
import torch,numpy as np,json,pickle,copy
from fusion import load
def verify():
 p=c.verify();a=json.loads((c.OUT/'protocol_amendment.json').read_text())
 for f,h in a['corrected_code'].items():assert c.sha(c.HERE/f)==h
 assert a['original_plan_sha256']==c.sha(c.OUT/'plan.json')
 return p
def derive(groups,teacher):
 out=[]
 for source in groups:
  r=dict(source)
  with torch.no_grad():a,b=teacher(torch.from_numpy(r['pair']),torch.from_numpy(r['query']))
  score=r['prior'].copy();mask=r['mask'];score[mask]+=(a.numpy()-b.numpy()[:,None])[mask];rows=np.max(np.where(r['allowed'],score,-np.inf),axis=1)<=0;protected=mask&rows[:,None]&(r['edge_labels']!=1)
  if not protected.any():continue
  r.update(teacher_reward=score,teacher_reject_rows=rows,protected=protected,known_negative=protected&(r['edge_labels']==0),unknown=protected&(r['edge_labels']<0),exempt_positive=mask&rows[:,None]&(r['edge_labels']==1));out.append(r)
 return out
def main():
 p=verify();torch.set_num_threads(1);locks={};counts=[]
 for seed in p['seeds']:
  teacher,_=load(next(r['path'] for r in p['start_models'] if r['seed']==seed))
  for phase in ['train','selection']:
   with (c.OUT/(phase+'_reject.pkl')).open('rb') as h:source=pickle.load(h)
   rr=derive(source,teacher);assert any(r['known_negative'].any() for r in rr)
   path=c.OUT/'seed_targets'/f's{seed}'/(phase+'.pkl');path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('wb') as h:pickle.dump(rr,h,protocol=5)
   locks[f'{seed}_{phase}']=dict(path=str(path),sha256=c.sha(path));counts.append(dict(seed=seed,phase=phase,groups=len(rr),protected=sum(int(r['protected'].sum()) for r in rr),known_negative=sum(int(r['known_negative'].sum()) for r in rr),unknown=sum(int(r['unknown'].sum()) for r in rr),exempt_positive=sum(int(r['exempt_positive'].sum()) for r in rr)));print('OWN-SEED TARGETS',counts[-1],flush=True)
 c.save(c.OUT/'seed_target_lock.json',locks);c.save(c.OUT/'seed_target_counts.json',counts)
if __name__=='__main__':main()
