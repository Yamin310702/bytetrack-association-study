"""Recreate exact training initialization and verify original artifacts/causal inputs."""
import common129 as c
import torch,numpy as np,json
from model95 import load as loadbase
from model129 import load,Safety,Adapter
def main():
 p=c.verify();checks=[];torch.set_num_threads(1)
 for seed in p['seeds']:
  for seq in p['scenes']:
   trained,meta=load(c.OUT/'models'/f's{seed}'/f'{seq}.pt');torch.manual_seed(seed)
   # Relink constructors consume RNG even when pretrained weights are then loaded.
   base,_=loadbase(next(x['path'] for x in p['models'] if x['seed']==seed and x['scene']==seq));teacher,_=loadbase(next(x['path'] for x in p['original_V95_models'] if x['seed']==seed and x['scene']==seq));initial=Safety(meta['norm']);diff={name:max(float((trained.state_dict()[k]-initial.state_dict()[k]).abs().max()) for k in trained.state_dict() if k.startswith(name+'.')) for name in ['source','conflict','risk']};assert all(v>0 for v in diff.values());assert all(torch.equal(trained.state_dict()[k],initial.state_dict()[k]) for k in ['cm','cs','sm','ss']);verified=0
   for fr in c.records(seq):
    if fr['frame']>p['train_end'][seq]:break
    for q in fr['extended']:
     assert 'labels' not in q and 'source_conflict' not in q
     assert all(ff<fr['frame'] for refs in q['source_refs'] for ff,k in refs)
     if not len(q['candidates']):continue
     pair=torch.tensor(q['pair'])[None];query=torch.tensor(q['query'])[None];adapter=Adapter(base,trained,1);adapter.bind([q])
     with torch.no_grad():before,no=base(pair,query);after,no2=adapter(pair,query)
     assert torch.equal(no,no2) and bool((after<=before+1e-6).all());verified+=1
   checks.append(dict(seed=seed,scene=seq,exact_initialization_recreated_including_pretrained_constructor_RNG=True,actual_head_weight_changes=diff,normalizers_unchanged=True,nonzero_strength_no_match_exact_and_score_nonincrease_queries=verified,past_only_source_refs=True))
 for r in p['models']+p['original_V95_models']+p['GT']:assert c.sha(r['path'])==r['sha256']
 for r in p['inputs']:assert c.sha(r['cache'])==r['cache_sha256']
 for f,h in p['input_hashes'].items():assert c.sha(f)==h
 lock=json.loads((c.OUT/'prediction_lock.json').read_text())
 for r in lock['files']:assert c.sha(r['path'])==r['sha256']
 u=json.loads((c.OUT/'uniform_diagnostic_plan.json').read_text());assert c.sha(c.OUT/'selection.json')==u['original_selection_sha256']
 c.save(c.OUT/'final_integrity_checks.json',dict(checks=checks,all_original_models_GT_caches_and_inputs_unchanged=True,all_predictions_unchanged=True,selection_unchanged_after_untrained_diagnostic=True,initialization_audit_note='This recreates both pretrained Relink constructor RNG draws; supersedes the standalone-initialization weight-distance values in earlier mechanism_checks.json. Training,weights,predictions andmetrics unaffected.'))
 print('VERIFIED',len(checks),'trained fold models, all original artifacts unchanged.')
if __name__=='__main__':main()
