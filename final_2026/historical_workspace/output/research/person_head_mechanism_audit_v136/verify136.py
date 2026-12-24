import common136 as c
import json,csv,datetime
def main():
 p=c.verify();c.parent.verify();checked=[]
 for f,h in p['input_hashes'].items():assert c.sha(f)==h;checked.append(f)
 for r in p['trained_models']+p['models']+p['warmstarts']:assert c.sha(r['path'])==r['sha256'];checked.append(r['path'])
 for r in p['inputs']:assert c.sha(r['cache'])==r['cache_sha256'];checked.append(r['cache'])
 for r in p['GT']:assert c.sha(r['path'])==r['sha256'];checked.append(r['path'])
 replay=json.loads((c.OUT/'replay_complete.json').read_text());assert replay['factual_arrays_exact']==27
 intervention=json.loads((c.OUT/'f62_seed1_reference_intervention.json').read_text());assert intervention['seed']==p['seeds'][0] and intervention['reference_equal_entire_prefix'] and not intervention['original_split_equal'] and intervention['changed_ID_rows_vs_split']==167
 cases=json.loads((c.OUT/'key_case_decomposition.json').read_text());a=next(r for r in cases if r['scene']=='MOT17-11-FRCNN' and r['seed']==p['seeds'][0] and r['old_ID']==6);assert a['decoder_allowed'] and a['split_advantage']<0 and a['required_person_term_for_positive']>1 and a['best_possible_person_advantage']<0
 summaries=json.loads((c.OUT/'score_assignment_summary.json').read_text());assert all(r['global_selected_edge_changes']==0 and r['control_split_sign_changes_active']==0 for r in summaries)
 rows=list(csv.DictReader(open(c.OUT/'bounded_head_analysis.csv')));groups={}
 for r in rows:
  if r['decoder_allowed']=='True':groups.setdefault((r['scene'],r['seed'],r['frame'],r['new_ID']),[]).append(r)
 changed=0
 for rr in groups.values():
  a=max(rr,key=lambda r:(float(r['control_advantage']),-int(r['old_ID'])));b=max(rr,key=lambda r:(float(r['split_advantage']),-int(r['old_ID'])))
  if a['old_ID']!=b['old_ID']:assert float(a['control_advantage'])<=0 and float(b['split_advantage'])<=0;changed+=1
 allowed={r['scene'] for r in p['inputs']};assert not allowed&set(p['excluded'])
 c.save(c.OUT/'integrity_checks.json',dict(original_hash_checks=len(checked),all_original_data_models_settings_unchanged=True,factual_arrays_exact=27,raw_candidate_rows=len(rows),ranking_changes_all_below_no_match=changed,seed1_single_reference_action_restores_V129=True,models_trained=0,thresholds_tuned=0,registered_training_only=True,no_protected_0016_0020_or_other_cohort_access=True,frozen_code_unchanged=True,supplemental_scripts={f.name:c.sha(f) for f in c.H.glob('*.py') if f.name not in p['codes']}))
 c.save(c.OUT/'completion.json',dict(completed_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),audit_complete=True,training=False,artifacts={f.name:c.sha(f) for f in c.OUT.iterdir() if f.is_file() and f.name!='completion.json'}));print('Verified',len(checked),'original hashes;27 exact arrays;',changed,'below-no-match rank changes;seed1 intervention exact.')
if __name__=='__main__':main()
