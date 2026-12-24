"""Causal current-frame features; no labels, GT owners or future observations."""
import common139 as c
import torch,numpy as np
def frame_features(fr,base,frozen,bias,aliases):
 out=[]
 for q in fr['extended']:
  x=torch.tensor(q['context'])[None];s=torch.tensor(q['source'])[None]
  with torch.inference_mode():
   sc,no=base(torch.tensor(q['pair'])[None],torch.tensor(q['query'])[None]);z=frozen.continuity_logit(x,s);person=frozen.identity_logit(x);prior=sc-4*z.sigmoid();fused=sc-4*(z-person.tanh()).sigmoid();a0=prior-no[:,None]-bias;af=fused-no[:,None]-bias;guard=torch.where(a0<=0,torch.minimum(prior,fused),fused)
  E=np.array([r['allowed'] and q['new_ID'] not in aliases and q['new_ID'] not in aliases.values() and r['old_ID'] not in aliases and r['old_ID'] not in aliases.values() for r in q['candidates']],bool)
  out.append(dict(q=q,prior=prior,fused=fused,guard=guard,no=no,A0=a0.numpy()[0],Af=af.numpy()[0],person_term=person.tanh().numpy()[0],risk=z.sigmoid().numpy()[0],E=E))
 for i,r in enumerate(out):
  extras=[]
  for j,cand in enumerate(r['q']['candidates']):
   same=[k for k in range(len(r['E'])) if k!=j and r['E'][k]];competitors=[(rr,k) for ii,rr in enumerate(out) if ii!=i for k,cc in enumerate(rr['q']['candidates']) if rr['E'][k] and cc['old_ID']==cand['old_ID']]
   b0=max([0.]+[float(r['A0'][k]) for k in same]);bf=max([0.]+[float(r['Af'][k]) for k in same]);s0=max([0.]+[float(rr['A0'][k]) for rr,k in competitors]);sf=max([0.]+[float(rr['Af'][k]) for rr,k in competitors]);a0=float(r['A0'][j]);af=float(r['Af'][j]);extras.append([a0,af,float(r['person_term'][j]),float(r['risk'][j]),a0-b0,af-bf,a0-s0,af-sf])
  r['features']=np.c_[r['q']['context'],np.array(extras,np.float32).reshape(-1,8)].astype(np.float32)
 return out

