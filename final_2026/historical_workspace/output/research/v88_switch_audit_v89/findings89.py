import common89 as c
import json,collections
p=c.verify();ee=json.loads((c.OUT/'case_evidence.json').read_text());stages=collections.Counter();gaps=collections.Counter();other=collections.Counter();important=[]
for e in ee:
 r=e['case']
 if r['primary_first_rejection']=='head_changes_prior_correct_assignment':
  for q in e['first_queries']:
   correct={x['det_index'] for x in q['candidates'] if x['target_IoU']>=.5}
   if q['prior_choice'] in correct and q['actual_choice'] not in correct:stages[q['stage']]+=1;gaps[q['gap']]+=1;break
 if r['primary_first_rejection']=='old_track_committed_other_box':other[e['first_old_commit']['stage']]+=1
 for q in e['first_queries']:
  if r['GT']==63 and r['switch_frame']==563 and r['method']=='joint_s20261201' and q['stage']=='low':
   a=next(a for a in q['candidates'] if a['det_index']==q['prior_choice']);important.append(dict(case=r['case'],frame=q['frame'],old_ID=q['track_id'],GT=r['GT'],det_index=a['det_index'],target_IoU=a['target_IoU'],prior_reward=a['prior_reward'],pair_residual=a['pair_residual'],no_match_residual=q['no_match_residual'],residual_delta=a['residual_delta'],scaled_residual=.25*a['residual_delta'],final_reward=a['final_reward'],bank_owners=q['slot_owners'],bank_frames=[s['frame'] for s in q['bank']],recent_owners=q['recent_source_owners'],actual_choice=q['actual_choice'],prior_choice=q['prior_choice']))
c.save(c.OUT/'findings.json',dict(primary_head_cases=sum(stages.values()),primary_head_stages=dict(stages),primary_head_gaps=dict(gaps),other_box_commit_stages=dict(other),G63_example=important,formula='R_final = R_prior + 0.25 * (pair_residual - no_match_residual). Residual outputs are unbounded linear outputs. A coefficient of0.25 is scaling, not clipping.',verified_local_scope=True));print(dict(stages),dict(gaps),dict(other))
