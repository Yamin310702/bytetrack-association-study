"""Describe exact score, eligibility, assignment and bounded-head mechanisms."""
import common136 as c
import json,csv,collections,pickle,sys,importlib,math
import numpy as np
sys.modules.setdefault('numpy._core.numeric',importlib.import_module('numpy.core.numeric'))
def main():
 p=c.verify();rows=list(csv.DictReader(open(c.OUT/'candidate_mechanism.csv')));queries=list(csv.DictReader(open(c.OUT/'query_mechanism.csv')))
 boolean=['long_gap','decoder_allowed','new_is_alias','new_is_used_source','source_is_alias','source_is_used_source','global_selected_control','global_selected_split']
 integer=['seed','frame','new_ID','old_ID']
 for r in rows:
  for k in boolean:r[k]=r[k]=='True'
  for k in integer:r[k]=int(r[k])
  for k in r:
   if k not in boolean+integer+['scene','category']:r[k]=float(r[k]) if r[k]!='' else None
  z=r['split_continuity_logit'];b=r['base_advantage'];r['best_possible_person_advantage']=b-4/(1+math.exp(-(z-1)));r['worst_possible_person_advantage']=b-4/(1+math.exp(-(z+1)));r['required_person_term_for_positive']=z-r['no_match_logit_boundary'] if r['no_match_logit_boundary'] is not None else None
 summaries=[]
 for seed in p['seeds']:
  rr=[r for r in rows if r['seed']==seed];active=[r for r in rr if r['decoder_allowed']];x=np.array([r['identity_term'] for r in active]);y=np.array([r['continuity_shift_vs_control'] for r in active]);net=np.array([r['net_risk_shift_vs_control'] for r in active]);qq=[r for r in queries if int(r['seed'])==seed];groups=collections.defaultdict(list)
  for r in active:groups[r['scene'],r['frame'],r['new_ID']].append(r)
  rankchanges=sum(max(v,key=lambda r:(r['control_advantage'],-r['old_ID']))['old_ID']!=max(v,key=lambda r:(r['split_advantage'],-r['old_ID']))['old_ID'] for v in groups.values())
  summaries.append(dict(seed=seed,raw_allowed_edges=len(rr),decoder_allowed_edges=len(active),alias_blocked_edges=len(rr)-len(active),alias_exclusion_reason_counts={k:sum(r[k] for r in rr) for k in boolean[2:6]},base_advantage_nonpositive_active=sum(r['base_advantage']<=0 for r in active),base_advantage_positive_active=sum(r['base_advantage']>0 for r in active),control_positive_active=sum(r['control_advantage']>0 for r in active),split_positive_active=sum(r['split_advantage']>0 for r in active),control_split_sign_changes_raw=sum((r['control_advantage']>0)!=(r['split_advantage']>0) for r in rr),control_split_sign_changes_active=sum((r['control_advantage']>0)!=(r['split_advantage']>0) for r in active),row_top_including_no_match_changes=sum(r['best_control']!=r['best_split'] for r in qq),row_top_candidate_ignoring_no_match_changes=rankchanges,global_selected_edge_changes=sum(r['global_selected_control']!=r['global_selected_split'] for r in rr),actual_selected_edges=sum(r['global_selected_split'] for r in rr),mean_abs_identity_term=float(np.mean(np.abs(x))),mean_abs_continuity_shift=float(np.mean(np.abs(y))),mean_abs_net_risk_shift=float(np.mean(np.abs(net))),identity_continuity_shift_correlation=float(np.corrcoef(x,y)[0,1]),relative_L1_residual=float(np.abs(net).sum()/np.abs(x).sum()),muted_to_split_sign_changes_active=sum((r['muted_advantage']>0)!=(r['split_advantage']>0) for r in active),mean_direct_person_score_gain_active=float(np.mean([r['direct_person_score_gain'] for r in active])),known_correct_active=sum(r['category']=='strict_correct' for r in active),correct_unreachable_by_person_only=sum(r['category']=='strict_correct' and r['best_possible_person_advantage']<=0 for r in active),wrong_person_active=sum(r['category'].startswith('wrong_person') for r in active),wrong_person_unrejectable_by_person_only=sum(r['category'].startswith('wrong_person') and r['worst_possible_person_advantage']>0 for r in active)))
 c.save(c.OUT/'score_assignment_summary.json',summaries);c.write(c.OUT/'bounded_head_analysis.csv',rows)
 keys=[r for r in rows if (r['scene'],r['frame'],r['new_ID'],r['old_ID']) in [('MOT17-11-FRCNN',62,17,6),('MOT17-05-FRCNN',254,54,29)]];c.save(c.OUT/'key_case_decomposition.json',keys)
 f62queries=[r for r in queries if r['scene']=='MOT17-11-FRCNN' and r['frame']=='62' and r['new_ID']=='17'];c.write(c.OUT/'f62_all_candidates.csv',[r for r in rows if r['scene']=='MOT17-11-FRCNN' and r['frame']==62 and r['new_ID']==17]);c.write(c.OUT/'f62_query_decisions.csv',f62queries)
 teachers=[]
 for seed in p['seeds']:
  seq='MOT17-11-FRCNN';t=json.loads((c.parent.parent.OUT/'teacher_targets'/f's{seed}_{seq}.json').read_text());model=next(r for r in p['trained_models'] if r['mode']=='split_targets' and r['seed']==seed and r['scene']==seq)
  import torch
  d=torch.load(model['path'],map_location='cpu',weights_only=False);assert seq not in d['fit_scenes'] and seq not in t['fit_scenes'];assert not any(a['scene']==seq for a in t['actions']);teachers.append(dict(seed=seed,held_video=seq,held_entire_video_excluded=True,f62_direct_training_target_present=False,f62_teacher_protection_present=False,fit_scenes=d['fit_scenes']))
 c.save(c.OUT/'teacher_scope.json',teachers)
 natural=pickle.load(open(c.parent.OUT/'natural_examples.pkl','rb'));audits=pickle.load(open(c.parent.AUDIT/'natural_audit.pkl','rb'));lookup={(r['scene'],r['view'],r['frame'],r['new_ID'],r['old_ID']):r for r in audits};maskcount=collections.Counter();groups=collections.defaultdict(collections.Counter)
 for r in natural:
  if r['view']!='extended':continue
  for j,old in enumerate(r['candidate_IDs']):
   a=lookup[r['scene'],r['view'],r['frame'],r['new_ID'],old]
   if r['allowed'][j] and a['label']>=0:groups[a['category']]['identity_supervised' if r['identity_labels'][j]>=0 else 'identity_masked']+=1
 c.save(c.OUT/'identity_mask_coverage.json',{k:dict(v) for k,v in groups.items()})
 changes=list(csv.DictReader(open(c.OUT/'person_muted_action_changes.csv')));c.save(c.OUT/'muting_summary.json',dict(added_actions=len([r for r in changes if r['change']=='muted_added']),removed_actions=len([r for r in changes if r['change']=='muted_removed']),categories={typ:dict(collections.Counter(r['category'] for r in changes if r['change']==typ)) for typ in ['muted_added','muted_removed']},counterfactual_only_not_model_comparison=True))
 print(json.dumps(summaries,indent=2));print('F62',[(r['seed'],r['decoder_allowed'],r['no_match_logit_boundary'],r['best_possible_person_advantage'],r['required_person_term_for_positive']) for r in keys if r['frame']==62])
if __name__=='__main__':main()
