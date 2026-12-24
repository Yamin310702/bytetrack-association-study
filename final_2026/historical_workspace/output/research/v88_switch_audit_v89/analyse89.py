"""Offline operational labels and counterfactual evidence; never tunes a parameter."""
import common89 as c
import json,csv,gzip,collections,numpy as np
from pathlib import Path
def read(p):return list(csv.DictReader(p.open()))
def main():
 p=c.verify();owner=c.module('v89_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;iou=c.module('v89_iou',c.ROOT/'modular_bytetrack/assignment.py').iou_matrix
 events=[r for r in read(c.OUT/'switch_events.csv') if r['joint_only_event']=='True'];cases=[];querydetails=[];examples=[];counts=collections.defaultdict(collections.Counter);commitsall={};queriesall={};statesall={};matches=read(c.a.OUT/'tracking/validation/CLEAR_matches.csv');clear={(r['variant'],r['sequence'],int(r['frame'])+p['boundaries'][r['sequence']],int(r['gt_id'])):int(r['track_id']) for r in matches};switches=collections.defaultdict(list)
 for r in matches:
  if r['variant']=='V82' and r['IDSW']=='True':switches[r['sequence'],int(r['gt_id'])].append(int(r['frame'])+p['boundaries'][r['sequence']])
 for inp in c.a.b.b.c.verify()['full_inputs']:
  seq=inp['sequence'];assert seq in p['scenes'];N=inp['info']['validation_frames'];gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,N+1)};z=np.load(next(x['path'] for x in p['inputs'] if x['scene']==seq));queries=collections.defaultdict(list);commits={};states={};ocache={}
  with gzip.open(c.OUT/'traces'/f'{seq}.jsonl.gz','rt') as fh:
   for line in fh:
    r=json.loads(line);key=r['method'],r['frame'],r.get('track_id')
    if r['kind']=='query':queries[key].append(r)
    elif r['kind']=='commit':commits[key]=r
    elif r['kind']=='state':states[key]=r
  def dets(f):lo,hi=z['offsets'][f-1:f+1];return z['boxes'][lo:hi]
  def boxowner(f,box):
   key=f,tuple(box)
   if key not in ocache:ocache[key]=owner(box,gg[f])
   return ocache[key]
  def mixed(f,box):
   r=gg[f];b=r[:,2:6].copy();b[:,2:]+=b[:,:2];a=np.asarray(box);inter=np.maximum(np.minimum(a[2:],b[:,2:])-np.maximum(a[:2],b[:,:2]),0).prod(1);area=max(float((a[2:]-a[:2]).prod()),1e-12);ctr=(b[:,:2]+b[:,2:])/2;inside=((ctr>a[:2])&(ctr<a[2:])).all(1);return int(((r[:,6]!=0)&(r[:,7]==1)&inside&(inter/area>=.2)).sum())>=2
  def gtbox(f,g):
   rr=gg[f];rr=rr[(rr[:,1]==g)&(rr[:,6]!=0)&(rr[:,7]==1)]
   if len(rr)!=1:return None
   b=rr[0,2:6].copy();b[2:]+=b[:2];return b
  def correct(f,g):
   b=gtbox(f,g);d=dets(f)
   return np.flatnonzero(iou([b],d[:,:4])[0]>=.5).tolist() if b is not None and len(d) else []
  def annotate(q,g):
   rr=dict(q);f=q['frame'];rr['slot_owners']=[boxowner(s['frame'],s['box']) for s in q['bank']];rr['recent_source_owners']=[boxowner(s['frame'],s['box']) for s in q['source_history'][-2:]];rr['known_other_slots']=sum(x is not None and x!=g for x in rr['slot_owners']);rr['unknown_slots']=sum(x is None for x in rr['slot_owners']);rr['known_same_slots']=sum(x==g for x in rr['slot_owners']);rr['candidates']=[dict(a,owner=boxowner(f,a['box']),target_IoU=float(iou([gtbox(f,g)],[a['box']])[0,0]) if gtbox(f,g) is not None else 0) for a in q['candidates']];return rr
  for e in [e for e in events if e['scene']==seq]:
   method=e['method'];f=int(e['frame']);prev=int(e['previous_match_frame']);g=int(e['GT']);old=int(e['old_ID']);new=int(e['new_ID']);case=f'{method}:{seq}:G{g}:{f}';ev=commits[method,f,new];detk=ev['det_index'];first=next(ff for ff in range(prev+1,f+1) if correct(ff,g));good=correct(first,g);clean=[k for k in good if boxowner(first,dets(first)[k,:4])==g];qs=[annotate(q,g) for q in queries[method,first,old]];st=states.get((method,first,old));old_ev=commits.get((method,first,old));actual_oldgood=old_ev is not None and old_ev['det_index'] in good;rejected=[q for q in qs if q['actual_choice'] not in good];gated=[(q,a) for q in qs for a in q['candidates'] if a['det_index'] in good and a['allowed']];positive=[(q,a) for q,a in gated if a['final_reward']>0];priorrestore=[q for q in rejected if q['prior_choice'] in good];ownrestore=[q for q in rejected if q['own_head_off_choice'] in good];motionrestore=[q for q in rejected if q['baseline_motion_choice'] in good];rivalrestore=[q for q in rejected if any(x['choice'] in good for x in q['rival_head_off_changes'])]
   if st is None or st['pre'] is None:reason='old_track_not_live'
   elif st['pre']['will_expire']:reason='old_track_expired'
   elif actual_oldgood:reason='old_track_also_has_GT_overlapping_box_CLEAR_chose_another'
   elif old_ev is not None:reason='old_track_committed_other_box'
   elif priorrestore:reason='head_changes_prior_correct_assignment'
   elif gated and not positive:reason='all_correct_allowed_rewards_nonpositive'
   elif positive:reason='positive_correct_edge_loses_assignment'
   elif any(dets(first)[k,4]<.6 for k in good) and not any(dets(first)[k,4]>=.6 for k in good) and first-st['pre']['last_seen']-1>4:reason='low_score_gap_ineligible'
   elif qs:reason='IoU_gate_rejects_correct_boxes'
   else:reason='no_eligible_stage_record'
   fqs=[annotate(q,g) for q in queries[method,f,old]];switchrestore=[q for q in fqs if q['prior_choice']==detk and q['actual_choice']!=detk];switchmotion=[q for q in fqs if q['baseline_motion_choice']==detk and q['actual_choice']!=detk]
   memory_tests=[]
   for q in qs+([] if first==f else fqs):
    if q['actual_choice'] in correct(q['frame'],g):continue
    for test in q.get('memory_counterfactuals',[]):
     k=test['choice'];go=correct(q['frame'],g)
     if k in go:
      unique=boxowner(q['frame'],dets(q['frame'])[k,:4])==g;label=test['intervention'];slot=int(label.rsplit('_',1)[1]) if label.startswith('remove_slot_') else None;so=q['slot_owners'][slot] if slot is not None else None;memory_tests.append(dict(frame=q['frame'],stage=q['stage'],intervention=label,choice=k,unique_owner_restored=unique,removed_slot_owner=so,removed_slot_frame=test.get('removed_slot_frame'),removed_known_other=slot is not None and so is not None and so!=g))
   bank=max(qs,key=lambda q:len(q['bank'])) if qs else None;newbirth=next((x for (m,ff,tid),x in commits.items() if m==method and tid==new and x['stage']=='birth'),None);handoffs=[r for r in matches if r['variant']==method and r['sequence']==seq and int(r['track_id'])==old and int(r['gt_id'])!=g and prev<int(r['frame'])+p['boundaries'][seq]<=f];r=dict(case=case,method=method,scene=seq,GT=g,switch_frame=f,old_ID=old,new_ID=new,previous_CLEAR_match=prev,switch_stage=ev['stage'],switch_det_index=detk,switch_det_owner=boxowner(f,ev['box']),first_useful_frame=first,first_useful_is_switch_frame=first==f,useful_boxes=len(good),unique_clean_boxes=len(clean),primary_first_rejection=reason,V82_has_CLEAR_match_at_first_useful=(('V82',seq,first,g) in clear),old_track_gap_first=first-st['pre']['last_seen']-1 if st and st['pre'] else None,first_useful_prior_restores=bool(priorrestore),first_useful_own_row_head_off_restores=bool(ownrestore),first_useful_rival_row_head_off_restores=bool(rivalrestore),first_useful_baseline_motion_restores=bool(motionrestore),switch_frame_prior_restores_exact_detection=bool(switchrestore),switch_frame_baseline_motion_restores_exact_detection=bool(switchmotion),total_bank_slots_first=len(bank['bank']) if bank else 0,recent_source_unique_clean_first=bool(bank and len(bank['recent_source_owners'])==2 and all(x==g for x in bank['recent_source_owners'])),known_other_bank_slots_first=bank['known_other_slots'] if bank else None,unknown_bank_slots_first=bank['unknown_slots'] if bank else None,memory_intervention_tested=any('memory_counterfactuals' in q for q in qs+fqs),memory_removal_restores_GT_overlap=bool(memory_tests),memory_removal_restores_unique_owner=any(x['unique_owner_restored'] for x in memory_tests),known_other_slot_removal_restores_unique_owner=any(x['unique_owner_restored'] and x['removed_known_other'] for x in memory_tests),old_ID_CLEAR_handoff_since_previous_match=bool(handoffs),new_track_birth_frame=newbirth['frame'] if newbirth else None,V82_same_GT_switch_within5=any(abs(x-f)<=5 for x in switches[seq,g]))
   r.update(switch_crop_mixed=mixed(f,ev['box']),first_useful_all_boxes_mixed=all(mixed(first,dets(first)[k,:4]) for k in good),first_useful_head_off_restores_unique_owner=any(q['prior_choice'] in clean for q in priorrestore),first_useful_head_pushes_prior_positive_correct_below_zero=any(a['prior_reward']>0 and a['final_reward']<=0 for q,a in gated),first_useful_old_ID_also_has_GT_overlap=actual_oldgood)
   r['memory_intervention_relevant']=any('memory_counterfactuals' in q and q['actual_choice'] not in correct(q['frame'],g) and any(a['allowed'] and a['det_index'] in correct(q['frame'],g) for a in q['candidates']) for q in qs+fqs)
   wrong_observations=[x for (mm,ff,tid),x in commits.items() if mm==method and tid==old and prev<ff<=f and boxowner(ff,x['box']) is not None and boxowner(ff,x['box'])!=g];wrong_observations.sort(key=lambda x:x['frame']);bad=wrong_observations[0] if wrong_observations else None
   r.update(first_unique_other_commit_frame=bad['frame'] if bad else None,first_unique_other_commit_EMA_write=bad['EMA_written'] if bad else False,first_unique_other_commit_bank_write=bad['bank_written'] if bad else False,known_other_slot_frames_first=';'.join(str(s['frame']) for s,who in zip(bank['bank'],bank['slot_owners']) if who is not None and who!=g) if bank else '')
   r['prior_restore_candidate_mixed']=any(mixed(first,dets(first)[q['prior_choice'],:4]) for q in priorrestore)
   r['head_cuts_positive_clean_correct_edge']=any(a['prior_reward']>0 and a['final_reward']<=0 and a['owner']==g for q,a in gated)
   cases.append(r);counts[method][reason]+=1
   for q in qs+([] if first==f else fqs):
    for a in q['candidates']:
     if a['det_index'] in correct(q['frame'],g) or a['det_index']==q['actual_choice']:querydetails.append(dict(case=case,method=method,scene=seq,GT=g,frame=q['frame'],stage=q['stage'],old_ID=old,gap=q['gap'],det_index=a['det_index'],det_owner=a['owner'],target_IoU=a['target_IoU'],allowed=a['allowed'],prior_reward=a['prior_reward'],final_reward=a['final_reward'],residual_delta=a.get('residual_delta'),pair_residual=a.get('pair_residual'),no_match_residual=q.get('no_match_residual'),prior_choice=q['prior_choice'],actual_choice=q['actual_choice'],own_head_off_choice=q['own_head_off_choice'],baseline_motion_choice=q['baseline_motion_choice'],known_other_slots=q['known_other_slots'],unknown_slots=q['unknown_slots'],slot_frames=';'.join(str(x['frame']) for x in q['bank']),slot_owners=';'.join(str(x) for x in q['slot_owners']),slot_attention=';'.join(f'{x:.4f}' for x in a.get('attention',[])),recent_source_owners=';'.join(str(x) for x in q['recent_source_owners'])))
   examples.append(dict(case=r,switch_commit=ev,first_old_state=st,first_old_commit=old_ev,first_queries=qs,switch_queries=fqs,memory_restoration_tests=memory_tests))
  print('ANNOTATED',seq,len(cases),flush=True)
 c.write(c.OUT/'extra_switch_cases.csv',cases);c.write(c.OUT/'matching_decisions.csv',querydetails);c.save(c.OUT/'case_evidence.json',examples)
 metrics=read(c.OUT/'tracking/validation/combined_metrics.csv');by={r['variant']:r for r in metrics};controls=[]
 for seed in p['seeds']:
  mo=by[f'motion_only_s{seed}'];jo=by[f'joint_s{seed}'];ba=by['V82'];controls.append(dict(seed=seed,V82_IDSW=int(ba['IDSW']),motion_only_IDSW=int(mo['IDSW']),joint_IDSW=int(jo['IDSW']),motion_only_minus_V82_IDSW=int(mo['IDSW'])-int(ba['IDSW']),joint_minus_motion_only_IDSW=int(jo['IDSW'])-int(mo['IDSW']),V82_IDF1=float(ba['IDF1']),motion_only_IDF1=float(mo['IDF1']),joint_IDF1=float(jo['IDF1']),V82_FN=int(ba['FN']),motion_only_FN=int(mo['FN']),joint_FN=int(jo['FN'])))
 c.write(c.OUT/'causal_controls.csv',controls)
 result=dict(case_count=len(cases),unique_scene_GT_frame_cases=len({(r['scene'],r['GT'],r['switch_frame']) for r in cases}),unique_people=len({(r['scene'],r['GT']) for r in cases}),event_accounting=read(c.OUT/'event_accounting.csv'),first_rejection_counts={k:dict(v) for k,v in counts.items()},case_flags={k:sum(bool(r[k]) for r in cases) for k in ['first_useful_prior_restores','first_useful_own_row_head_off_restores','first_useful_rival_row_head_off_restores','first_useful_baseline_motion_restores','switch_frame_prior_restores_exact_detection','switch_frame_baseline_motion_restores_exact_detection','memory_intervention_tested','memory_removal_restores_GT_overlap','memory_removal_restores_unique_owner','known_other_slot_removal_restores_unique_owner','old_ID_CLEAR_handoff_since_previous_match','V82_same_GT_switch_within5','switch_crop_mixed','first_useful_all_boxes_mixed','first_useful_head_off_restores_unique_owner','first_useful_head_pushes_prior_positive_correct_below_zero','first_useful_old_ID_also_has_GT_overlap','recent_source_unique_clean_first','memory_intervention_relevant','prior_restore_candidate_mixed','head_cuts_positive_clean_correct_edge']},controls=controls,interpretation='Local restoration is a same-state one-stage counterfactual, not a proven full-rollout recovery or deployable GT repair. Whole-scene motion-only controls measure aggregate component intervention including history feedback. Joint-only events and V82-only events can differ in timing; net difference is not number of uniquely caused failures. Ambiguous crop owners remain unknown. Seeds repeat cases on the same scenes, not independent episodes.',no_training_or_tuning=True,no_DanceTrack_inputs=True)
 result['bank_provenance']=dict(cases_with_known_other_slot_at_first_useful=sum(bool(r['known_other_bank_slots_first']) for r in cases),cases_with_all_slots_uniquely_same_person_at_first_useful=sum(r['total_bank_slots_first']>=2 and r['known_other_bank_slots_first']==0 and r['unknown_bank_slots_first']==0 for r in cases),cases_with_later_unique_other_commit=sum(r['first_unique_other_commit_frame'] is not None for r in cases),unique_other_commit_bank_writes=sum(r['first_unique_other_commit_bank_write'] for r in cases),unique_other_commit_EMA_writes=sum(r['first_unique_other_commit_EMA_write'] for r in cases))
 c.save(c.OUT/'analysis.json',result);print(json.dumps(result,indent=2));c.verify()
if __name__=='__main__':main()
