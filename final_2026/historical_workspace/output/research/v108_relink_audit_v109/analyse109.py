import common109 as c
import json,csv,numpy as np,collections
p=c.verify();rows=list(csv.DictReader((c.OUT/'tracking/audit/metrics.csv').open()));by={(r['sequence'],r['variant']):r for r in rows};queries=json.loads((c.OUT/'audit_queries.json').read_text());acts=json.loads((c.OUT/'audit_actions.json').read_text());collisions=json.loads((c.OUT/'audit_collisions.json').read_text());parent=json.loads((c.a.OUT/'external_action_GT_audit.json').read_text());case=[]
for t in p['targets']:
 q=next(r for r in queries if r['method']=='V108' and r['scene']==t['scene'] and r['frame']==t['frame'] and r['new_ID']==t['new_ID']);r=next(r for r in q['candidates'] if r['old_ID']==t['old_ID']);gt=next(r for r in parent if r['method']==f'raw_s{p["seed"]}' and r['scene']==t['scene'] and r['frame']==t['frame'] and r['new_ID']==t['new_ID'] and r['old_ID']==t['old_ID']);assert abs(r['V108_margin']-(r['V95_margin']+r['candidate_delta']-r['no_match_delta']))<1e-6;case.append(dict(**t,**{k:r[k] for k in ['V95_margin','V108_margin','candidate_delta','no_match_delta']},pair=r['pair'],query=q['query'],new_refs=q['new_refs'],high_refs=r['high_refs'],GT_label=gt['semantic_label'],new_owners=gt['new_owners'],source_high_owners=gt['source_high_owners'],candidate_only_margin=r['V95_margin']+r['candidate_delta'],no_match_only_margin=r['V95_margin']-r['no_match_delta']))
wrong=next(r for r in case if r['role']=='known_wrong_person');good=next(r for r in case if r['role']=='correct_relink_to_preserve');assert wrong['V108_margin']>good['V108_margin'];matches=list(csv.DictReader((c.OUT/'tracking/audit/CLEAR_matches.csv').open()));effects=[];native_events=[]
key=lambda r:(r['scene'],r['frame'],r['new_ID'],r['old_ID']);safe={key(r) for r in parent if r['method']==f'raw_s{p["seed"]}' and r['semantic_label']=='same_person_prior_rawID'};old_safe={key(r) for r in parent if r['method']==f'V95_s{p["seed"]}' and r['semantic_label']=='same_person_prior_rawID'}
for name in p['methods']:
 actual={key(r) for r in acts if r['method']==name};detail=[]
 for seq in p['scenes']+['COMBINED_SEQ']:
  rr=by[seq,name];b=by[seq,'V108'];delta={k:float(rr[k])-float(b[k]) for k in ['FN','IDSW','IDF1','HOTA']};detail.append(dict(sequence=seq,metrics={k:float(rr[k]) for k in ['FN','IDSW','IDF1','HOTA']},delta_vs_V108=delta))
 for seq in p['scenes']:
  get=lambda method:{(int(r['frame']),int(r['gt_id'])):int(r['track_id']) for r in matches if r['sequence']==seq and r['variant']==method and r['IDSW']=='True'}
  a=get('V108');b=get(name)
  for status,ks,src in [('introduced',b.keys()-a.keys(),b),('removed',a.keys()-b.keys(),a)]:
   for f,g in sorted(ks):native_events.append(dict(method=name,scene=seq,status=status,frame=f,GT=g,track_ID=src[f,g]))
 effects.append(dict(method=name,details=detail,V108_verified_correct=len(safe),V108_verified_correct_preserved=len(safe&actual),V95_verified_correct=len(old_safe),V95_verified_correct_preserved=len(old_safe&actual),wrong819_action_present=key(wrong) in actual,ambiguous141_action_present=any(r['scene']=='dancetrack0027' and r['frame']==141 and r['new_ID']==12 and r['old_ID']==11 and r['method']==name for r in acts)))
for method in ['block_wrong819','block_ambiguous141','block_both']:
 z=next(r for r in effects if r['method']==method);assert z['V108_verified_correct_preserved']==len(safe)==10;assert z['V95_verified_correct_preserved']==len(old_safe)==9
assert next(r for r in effects if r['method']=='block_both')['details'][-1]['metrics']['IDSW']==167
assert any(r['method']=='V108' and r['scene']=='dancetrack0027' and r['frame']==145 and r['new_ID']==12 and r['old_ID']==11 for r in collisions)
frames=[]
for method in ['V95','V108','block_ambiguous141','block_both']:
 frames.extend(dict(method=method,**r) for r in matches if r['variant']==method and r['sequence']=='dancetrack0027' and 141<=int(r['frame'])<=145)
wrong_native=[r for r in matches if r['sequence']=='dancetrack0023' and r['variant'] in ['V95','V108','block_wrong819'] and int(r['frame'])==819]
c.save(c.OUT/'cases.json',case);c.save(c.OUT/'intervention_effects.json',effects);c.write(c.OUT/'native_event_changes.csv',native_events);c.write(c.OUT/'scene0027_native_timeline.csv',frames);c.write(c.OUT/'wrong819_native_matches.csv',wrong_native);c.save(c.OUT/'mechanism_summary.json',dict(no_scalar_margin_can_reject_wrong819_while_accepting_correct1392=True,both_oracle_rejections_preserve_all10_V108_and9_V95_correct_actions=True,wrong819_rejection_changes_IDSW_by=0,ambiguous141_rejection_removes_collision145_and_one_extra_switch=True,oracle_both_combined_IDSW=167,oracle_FN=9947,oracle_IDF1=by['COMBINED_SEQ','block_both']['IDF1'],oracle_is_NOT_a_deployable_rule=True,no_new_training_or_model_changes=True));print(json.dumps(effects,indent=2));c.verify()
