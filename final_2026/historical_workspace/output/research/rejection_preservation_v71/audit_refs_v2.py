import common as c
import retarget as rt
import torch,pickle,json
from fusion import load
helper=c.module('v71_reference_validation',c.HERE/'train_v2.py')
def main():
 p=rt.verify();torch.set_num_threads(1)
 with open(p['old_groups']['selection']['path'],'rb') as h:groups=pickle.load(h)
 legacy=helper.read(p['legacy_selection']);val=helper.pack(legacy);scenes=[r[3] for r in legacy];rows=[]
 for seed in p['seeds']:
  target=json.loads((c.OUT/'seed_target_lock.json').read_text())[f'{seed}_selection'];assert c.sha(target['path'])==target['sha256']
  with open(target['path'],'rb') as h:rejects=pickle.load(h)
  for arm,key in [('V66_frozen','start_models'),('V69_frozen','V69_models')]:
   model,_=load(next(r['path'] for r in p[key] if r['seed']==seed));metrics=helper.validate(model,val,scenes,groups,rejects);rows.append(dict(seed=seed,arm=arm,**metrics));print('REFERENCE VALIDATION',seed,arm,metrics['known_flips'],metrics['flip_rate'],flush=True)
 c.save(c.OUT/'reference_validation.json',rows)
if __name__=='__main__':main()
