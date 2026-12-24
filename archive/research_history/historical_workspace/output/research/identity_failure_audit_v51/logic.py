import numpy as np

def transitions(matches):
 last={};track_owner={};events=[]
 for r in sorted(matches,key=lambda r:(int(r['frame']),int(r['gt_id']))):
  f,g,t=int(r['frame']),int(r['gt_id']),int(r['track_id']);prior=last.get(g);sw=bool(prior and prior[1]!=t);assert sw==(str(r['IDSW']).lower()=='true'),('CLEAR flag mismatch',r,prior)
  if sw:events.append(dict(frame=f,gt_id=g,old_track=prior[1],previous_match_frame=prior[0],new_track=t,prior_new_track_GT=track_owner.get(t),unmatched_gap=f-prior[0]-1))
  last[g]=(f,t);track_owner[t]=g
 return events

def classify(q):
 if not q['GT_present']:return 'GT_not_annotated'
 if q['old_outputs_correct_owner']:return 'old_track_still_outputs_target_proxy'
 if q['cached_support']==0:return 'no_cached_detection_IoU05'
 if q['clean_support']==0:return 'cached_owner_ambiguous'
 if not q['old_source_clean']:return 'old_source_ownership_uncertain'
 if not q['old_retained']:return 'old_track_expired'
 if not q['old_confirmed']:return 'old_track_not_confirmed'
 if not q['eligible_target_count']:return 'score_or_gap_scope_exclusion'
 if not q['potential_gate_pass_count']:return 'candidate_gate_exclusion'
 if q['actual_target_edges']==0:
  if q['old_selected_det'] is not None:return 'old_track_consumed_before_target_stage'
  if q['target_taken_by_other']:return 'target_taken_before_old_stage'
  return 'target_not_in_actual_stage'
 if q['max_target_reward'] is not None and q['max_target_reward']<=0:return 'target_score_veto'
 if q['old_selected_owner'] is not None and q['old_selected_owner']!=q['gt_id']:
  if q['old_selected_reward'] is not None and q['old_selected_reward']>q['max_target_reward']+1e-8:return 'other_person_higher_row_reward'
  return 'global_competition_other_person'
 if q['old_selected_det'] is not None:return 'selected_owner_unknown'
 return 'positive_target_global_competition'

def origin(event,birth_frame):
 if event['prior_new_track_GT'] not in [None,event['gt_id']]:return 'existing_track_from_other_GT'
 if birth_frame>event['previous_match_frame']:return 'new_track_created_after_previous_match'
 return 'older_track_reassociation'
