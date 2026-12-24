"""Training-only held-scene ranking diagnostic, not tracking performance."""
import common105 as c
import json,pickle,torch,numpy as np
from model105 import load
p=c.verify();data=pickle.load((c.OUT/'examples.pkl').open('rb'));out=[];summaries=[]
for seed in p['seeds']:
 for seq in p['scenes']:
  model,_=load(c.OUT/'models'/f's{seed}/oof/{seq}.pt')
  for r in data['ranks']:
   if r['scene']!=seq:continue
   with torch.inference_mode():a,an=model(torch.tensor(r['posp'])[None,None],torch.tensor(r['posq'])[None]);b,bn=model(torch.tensor(r['negp'])[None,None],torch.tensor(r['negq'])[None]);margin=float((a[:,0]-an-b[:,0]+bn)[0])
   out.append(dict(seed=seed,scene=seq,frame=r['frame'],old_ID=r['old_ID'],pos_new=r['pos_new'],neg_new=r['neg_new'],margin=margin,correct=margin>0))
 rr=[r for r in out if r['seed']==seed];summaries.append(dict(seed=seed,correct_tuples=sum(r['correct'] for r in rr),tuples=len(rr),unique_groups=len({(r['scene'],r['old_ID'],r['pos_new'],r['neg_new']) for r in rr}),warning='8snapshots/4groupsaredevelopmentdiagnostics,notindependenttrialssafetyevidence.'))
c.save(c.OUT/'OOF_rival_rank_check.json',dict(summary=summaries,rows=out));print(json.dumps(summaries,indent=2))
