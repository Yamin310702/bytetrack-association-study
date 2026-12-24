"""Read-only internal-query reference; no selection or fitting."""
import common90 as c
import torch,numpy as np,pickle,json
from model82 import load
from net88 import load as loadold,tensors
from train90 import targets,assess
def main():
 p=c.verify();torch.set_num_threads(1);rows=pickle.load(open(c.OUT/'examples.pkl','rb'));va=[r for r in rows if r['phase']=='selection'];x=tensors(va);t=targets(va);base,_=load(p['checkpoint']);rr=[]
 for s in p['seeds']:
  m,_=loadold(c.a.OUT/'models/joint'/f's{s}/best.pt',base);m.variant='reference';v=assess(m,x,t);rr.append(dict(method=f'V88_s{s}',**v))
 c.save(c.OUT/'reference_internal_queries.json',rr);print(json.dumps(rr,indent=2))
if __name__=='__main__':main()
