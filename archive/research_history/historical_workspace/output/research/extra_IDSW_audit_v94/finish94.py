"""Integrity and observational summaries; never selects or tunes on internal results."""
import common94 as c
import json,csv,collections,gzip,pickle,numpy as np

def read(path):return list(csv.DictReader(path.open()))
def main():
 p=c.verify();pilot=json.loads((c.OUT/'pilot_plan.json').read_text());assert c.sha(c.OUT/'pilot_plan.json')==json.loads((c.OUT/'pilot_lock.json').read_text())['sha256']
 for f,h in pilot['code'].items():assert c.sha(c.H/f)==h
 sel=json.loads((c.OUT/'selection.json').read_text());assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256'];assert sel['train_metrics_sha256']==c.sha(c.OUT/'tracking/train/metrics.csv')
 metrics={phase:read(c.OUT/'tracking'/phase/'metrics.csv') for phase in ['train','internal']};combined={phase:[r for r in rr if r['sequence']=='COMBINED_SEQ'] for phase,rr in metrics.items()};changes=[]
 for phase in ['train','internal']:
  base={r['sequence']:r for r in metrics[phase] if r['variant']=='V82'}
  for r in metrics[phase]:
   if r['variant']=='V82':continue
   b=base[r['sequence']];changes.append(dict(phase=phase,method=r['variant'],scene=r['sequence'],delta_FN=int(r['FN'])-int(b['FN']),delta_IDSW=int(r['IDSW'])-int(b['IDSW']),delta_IDF1=float(r['IDF1'])-float(b['IDF1'])))
  for r in json.loads((c.OUT/f'{phase}_prediction_lock.json').read_text()):assert c.sha(r['path'])==r['sha256']
  z=read(c.OUT/'tracking'/phase/'independent_identity.csv');assert all(r['independent_exact']=='True' for r in z) and len(z)==(12 if phase=='train' else 6)
 # Exact baseline native reproduction, including full scene summaries.
 old={(r['sequence'],r['variant']):r for r in read(c.a.OUT/'tracking/internal/metrics.csv')}
 for r in metrics['internal']:
  if r['variant']=='V82':
   for k in ['FN','FP','IDSW','Frag','IDF1','HOTA']:assert abs(float(r[k])-float(old[r['sequence'],'V82'][k]))<1e-9
 actions={ph:json.loads((c.OUT/f'{ph}_actions.json').read_text()) for ph in ['train','internal']};internal_actions=[x for x in actions['internal'] if x['frame']>p['train_end'][x['scene']]];dec=json.loads((c.OUT/'internal_decisions.json').read_text());idec=[x for x in dec if x['frame']>p['train_end'][x['scene']]]
 assert not internal_actions and len(idec)==7 and all(not x['accepted'] and x['score']<.9 for x in idec)
 c.write(c.OUT/'metric_changes.csv',changes);cases=read(c.OUT/'extra_IDSW_cases.csv');priority=[r for r in cases if r['old_source_blocker']=='not_in_same_stage_candidate_pool'];assert len(priority)==3 and all(r['stage']=='low' for r in priority)
 summary=dict(audit=json.loads((c.OUT/'audit_summary.json').read_text()),training_combined=combined['train'],internal_combined=combined['internal'],selected_method=sel['selected_method'],selected_cosine=sel['selected_cosine'],selected_only_on_training=True,train_actions=len(actions['train']),new_internal_actions=len(internal_actions),internal_candidates_after_structural_filters=len(idec),internal_candidate_min_cosine=min(x['score'] for x in idec),internal_candidate_max_cosine=max(x['score'] for x in idec),low_stage_priority_before_lost_recovery_cases=3,old_source_now_assigned_other_GT=sum(bool(r['old_source_now_matches_GT']) and r['old_source_now_matches_GT']!=r['GT'] for r in cases),conclusion='No validated improvement on internal419frames: selected conservative rule makes zero new relinks there, so FN3239/IDSW31/IDF173.151 unchanged. Do not relax thresholds after seeing internal failures. V82 retained. Training benefit is one relink in one scene only, not generalizable evidence.',next='Collect training-only new-confirmation-vs-retained-ID examples incl hard negative other-person sources and two-track rivalry. Learn recovery eligibility/identity preference preserving no-match rejection, then freeze once before evaluation. No demonstrated safe switch-reduction solution yet.')
 c.save(c.OUT/'final_analysis.json',summary);c.save(c.OUT/'checks.json',dict(frozen_original_audit_plan_verified=True,pilot_code_and_plan_unchanged=True,selection_train_only_locked_before_internal=True,independent_IDTP_checks=18,V82_internal_native_metrics_reproduced=True,all_output_boxes_preserved=True,no_duplicate_output_IDs=True,all_prediction_hashes_verified=True,GT_not_in_pilot_inference=True,no_DanceTrack_inputs=True,internal_new_relinks=0,internal_metrics_unchanged=True,thresholds_not_relaxed_after_internal_results=True,no_solution_promoted=True));print(json.dumps(summary,indent=2));c.verify()
if __name__=='__main__':main()
