"""Paired query diagnostics on the identical locked data; no fitting or selection."""
import common92 as c
import torch,numpy as np,pickle,json,collections
from model82 import load
from net90 import load as loadnew,tensors
from loss92 import targets,ranking,assess

def main():
 p=c.verify();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);base,_=load(p['checkpoint']);rows=pickle.load(open(p['examples_path'],'rb'));summary=[];details=[]
 for seed in p['seeds']:
  for name,path in [('bound_only',p['controls'][f'bound_only_s{seed}']['path']),('pair_rank',c.OUT/'models'/f's{seed}/best.pt')]:
   m,d=loadnew(path,base)
   for phase in ['train','selection']:
    rr=[r for r in rows if r['phase']==phase];x=tensors(rr);t=targets(rr);v=assess(m,x,t)
    with torch.inference_mode():o=m(**x);_,mask,pg,zg=ranking(o,x,t)
    v.update(seed=seed,model=name,phase=phase,epoch=d['epoch'],kappa=d['kappa'],active_queries=int(mask.any(2).any(1).sum()));summary.append(v)
    for i,j,k in mask.nonzero().tolist():
     details.append(dict(seed=seed,model=name,phase=phase,case=rr[i]['case'],chosen_position=j,rival_position=k,rival_label=int(t['y'][i,k]),prior_margin=float(pg[i,j,k]),final_margin=float(zg[i,j,k]),erosion=max(0.,float(pg[i,j,k]-zg[i,j,k])),reversal=bool(pg[i,j,k]>0 and zg[i,j,k]<=0)))
 keys=list(dict.fromkeys(k for x in summary for k in x));c.write(c.OUT/'paired_query_summary.csv',[{k:x.get(k,None) for k in keys} for x in summary]);c.write(c.OUT/'paired_query_margins.csv',details);print(json.dumps(summary,indent=2));c.verify()
if __name__=='__main__':main()
