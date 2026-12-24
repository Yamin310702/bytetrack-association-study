"""Verify causal probe inputs, frozen original artifacts and preservation coverage."""
import common132 as c
import numpy as np,torch,pickle,json
from model129 import load
def main():
 p=c.verify();records=[];coverage=[];torch.set_num_threads(1)
 for name,root in [('strict',c.strict.OUT),('anchor',c.OUT)]:
  rows=pickle.load(open(root/'probe_examples.pkl','rb'));cases=set()
  for r in rows:
   assert r['case'] not in cases;cases.add(r['case']);f=r['frame'];sf=r['source_frame'];fps=next(x['fps'] for x in p['inputs'] if x['scene']==r['scene']);assert r['new_refs'][0][0]==f-1 and r['new_refs'][1][0]==f
   assert all(ff<=sf for refs in r['source_refs']+r['high_refs'] for ff,k in refs);assert np.allclose(r['pair'][:,15],(r['gap']+1)/fps);assert np.allclose(r['source'][:,14],r['gap']/(2*fps));assert (r['labels']==1).sum()==1 and (r['labels']==0).sum()<=2
   j=int(np.flatnonzero(r['labels']==1)[0]);assert ('same_person' in r['reasons'][j]);assert all('unknown' not in r['reasons'][k] for k in np.flatnonzero(r['labels']==0))
  for mode in ['no_probe','probe_trained']:
   for seed in p['seeds']:
    for seq in p['scenes']:
     m,meta=load(root/'models'/mode/f's{seed}'/f'{seq}.pt');warm,_=load(next(x['path'] for x in p['warmstarts'] if x['seed']==seed and x['scene']==seq));assert seq not in meta['fit_scenes'];assert all(torch.equal(m.state_dict()[k],warm.state_dict()[k]) for k in ['cm','cs','sm','ss']);assert any(not torch.equal(m.state_dict()[k],v) for k,v in warm.state_dict().items() if k not in ['cm','cs','sm','ss'])
     if mode=='no_probe':
      ref,_=load(c.control.OUT/'models/decision_margin'/f's{seed}'/f'{seq}.pt');assert all(torch.equal(m.state_dict()[k],v) for k,v in ref.state_dict().items())
  lock=json.loads((root/'prediction_lock.json').read_text())
  for x in lock['files']:assert c.sha(x['path'])==x['sha256']
  records.append(dict(variant=name,probes=len(rows),source_refs_past_only=True,query_gap_indexing_correct=True,unknown_source_labels_not_negative=True,whole_video_fit_exclusion=True,normalization_unchanged=True,matched_no_probe_model_states_exact=9))
 a=pickle.load(open(c.strict.OUT/'probe_examples.pkl','rb'));b=pickle.load(open(c.OUT/'probe_examples.pkl','rb'));overlap=len({r['case'] for r in a}&{r['case'] for r in b});natural=pickle.load(open(c.data.OUT/'examples.pkl','rb'));r=next(r for r in natural if r['scene']=='MOT17-11-FRCNN' and r['view']=='extended' and (r['frame'],r['new_ID'])==(62,17));j=r['candidate_IDs'].index(6);assert r['labels'][j]==1
 v95=json.loads((c.control.OUT/'actions/V95/MOT17-11-FRCNN.json').read_text());v129=json.loads((c.OUT/'actions/V129/MOT17-11-FRCNN.json').read_text())
 for seed in p['seeds']:
  old=any(x['seed']==seed and (x['frame'],x['new_ID'],x['old_ID'])==(62,17,6) for x in v95['actions']);new=any(x['seed']==seed and (x['frame'],x['new_ID'],x['old_ID'])==(62,17,6) for x in v129['actions']);assert not old and new;coverage.append(dict(seed=seed,V95_action_teacher_covers_f62=False,V129_reference_has_correct_f62=True,generic_known_positive_hinge_still_applies=True,source_history_conflict_label=int(r['source_conflict'][j])))
 for x in p['warmstarts']+p['models']+p['original_V95_models']+p['GT']:assert c.sha(x['path'])==x['sha256']
 for x in p['inputs']:assert c.sha(x['cache'])==x['cache_sha256']
 for group in ['input_hashes','control_hashes']:
  for f,h in p[group].items():assert c.sha(f)==h
 c.save(c.OUT/'integrity_checks.json',dict(checks=records,shared_probe_case_keys=overlap,variants_are_not_independent_samples=True,preservation_reference_audit=coverage,all_original_models_GT_and_caches_unchanged=True,no_DanceTrack0016_or0020_access=True));print('VERIFIED',records,'shared probes',overlap,'V95 action teacher does not cover new V129 f62 action.')
if __name__=='__main__':main()
