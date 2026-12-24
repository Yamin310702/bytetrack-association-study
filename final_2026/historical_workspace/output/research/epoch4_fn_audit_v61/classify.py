"""Interpret actual trace, without proposing or applying a counterfactual match."""
def detection_disposition(k,stages,events,outputids):
 e=next((e for e in events if e['det_index']==k),None)
 if e is not None:
  if e['track_id'] in outputids:return dict(category='emitted_output',stage=e['stage'],track_id=e['track_id'])
  if e['stage']=='birth':return dict(category='birth_waiting_confirmation',stage='birth',track_id=e['track_id'])
 details=[];rows=0;gates=0;positives=0
 for s in stages:
  if k not in s['indices']:continue
  detail=dict(stage=s['stage'],pool_size=len(s['pool']),IoU_allowed_rows=0,positive_reward_rows=0)
  rows+=len(s['pool'])
  if s['pool']:
   j=s['indices'].index(k);allowed=s['allowed'][:,j];gates+=int(allowed.sum());detail['IoU_allowed_rows']=int(allowed.sum());detail['maximum_IoU']=float(s['overlap'][:,j].max())
   if 'reward' in s:
    pos=allowed&(s['reward'][:,j]>0);positives+=int(pos.sum());detail['positive_reward_rows']=int(pos.sum());detail['maximum_allowed_reward']=float(s['reward'][allowed,j].max()) if allowed.any() else None
   else:positives+=int(allowed.sum());detail['positive_reward_rows']=int(allowed.sum())
  details.append(detail)
 category='positive_edges_not_assigned' if positives else 'all_allowed_edges_nonpositive' if gates else 'all_eligible_rows_fail_IoU' if rows else 'no_eligible_track_rows'
 return dict(category=category,stage_details=details,eligible_rows_across_stages=rows,IoU_allowed_rows=gates,positive_rows=positives)

def route(t,k,score,frame,stages,events,predictions):
 tid=t['id'];gap=frame-t['last_seen']-1;out=dict(track_id=tid,det_index=int(k),gap=gap,source_frame=t['last_seen'],source_box=t['box'].tolist(),prediction=predictions[tid].tolist(),source_confirmed=t['confirmed']);assigned=next((e for e in events if e['track_id']==tid and e['stage']!='birth'),None)
 if t['confirmed']:
  name='high' if score>=.6 else 'low' if gap==0 else 'recovery'
 else:name='confirmation'
 out['stage']=name;s=next(x for x in stages if x['stage']==name)
 def finish(category,rank,**kw):return dict(out,category=category,rank=rank,**kw)
 if tid not in s['pool']:
  if assigned is not None:return finish('source_used_in_earlier_stage',60,selected_stage=assigned['stage'],selected_det_index=assigned['det_index'])
  if t['confirmed'] and score<.6 and gap>4:return finish('low_score_gap_scope_exceeded',55)
  if not t['confirmed'] and score<.6:return finish('tentative_requires_high_score',50)
  return finish('stage_pool_unresolved',0)
 if k not in s['indices']:
  if not t['confirmed'] and score<.6:return finish('tentative_requires_high_score',50)
  return finish('detection_not_in_stage_candidates',45)
 i=s['pool'].index(tid);j=s['indices'].index(k);out.update(track_detection_IoU=float(s['overlap'][i,j]),minimum=float(s['minimum']),IoU_allowed=bool(s['allowed'][i,j]))
 if not s['allowed'][i,j]:return finish('confirmation_IoU_gate' if name=='confirmation' else 'matching_IoU_gate',70)
 pairs=s['pairs'];selected_row=next((b for a,b in pairs if a==i),None);selected_col=next((a for a,b in pairs if b==j),None)
 out.update(selected_det_index=s['indices'][selected_row] if selected_row is not None else None,selected_track_for_detection=s['pool'][selected_col] if selected_col is not None else None)
 if (i,j) in pairs:return finish('selected_edge_but_FN',100)
 if name=='confirmation':return finish('confirmation_assignment_competition',90)
 learned=bool(s['modelmask'][i,j]);w=float(s['reward'][i,j]);out.update(learned=learned,reward=w,prior=float(s['prior'][i,j]),pair_correction=float(s['pair_correction'][i,j]),no_match_score=float(s['no_match'][i]),EMA_cosine=float(s['cosine'][i,j]))
 if w<=0:return finish('learned_nonpositive_reward' if learned else 'geometry_fallback_nonpositive_reward',80)
 if selected_row is not None or selected_col is not None:return finish('positive_edge_assignment_competition',90)
 return finish('positive_edge_unresolved',0)
