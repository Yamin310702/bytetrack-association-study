"""Reproduce training-only evidence bookkeeping and same-state score diagnostics."""
import common100 as c
import json,csv,collections,numpy as np,torch
from model99 import load
p=c.verify();P=c.OUT;e=json.loads((P/'real_handoff_evidence.json').read_text());hits={};hist=collections.defaultdict(list)
for r in csv.DictReader((P/'tracking/mining/CLEAR_matches.csv').open()):
 hits[r['sequence'],r['variant'],int(r['frame']),int(r['track_id'])]=r;hist[r['sequence'],r['variant'],int(r['gt_id'])].append((int(r['frame']),int(r['track_id'])))
for r in e:
 prior=[x for x in hist[r['sequence'],r['generator'],r['current_GT']] if x[0]<r['frame']];hit=hits.get((r['sequence'],r['generator'],r['frame'],r['source']));r['target_had_prior_native_match']=bool(prior);r['prior_target_native_ID']=prior[-1][1] if prior else None;r['current_native_switch']=bool(hit and int(hit['gt_id'])==r['current_GT'] and hit['IDSW']=='True')
c.save(P/'real_handoff_evidence.json',e);c.save(P/'handoff_native_role.json',dict(records=len(e),actual_native_switch_records=sum(r['current_native_switch'] for r in e),target_first_native_match_records=sum(not r['target_had_prior_native_match'] for r in e),unique_actual_switch_frame_GT_detection_keys=len({(r['sequence'],r['frame'],r['current_GT'],r['det_index']) for r in e if r['current_native_switch']}),scope='Identity contamination is not equivalent to an immediate CLEAR IDSW; some targets are first matched or source already reassigned. No label/loss/selection changes.'))
oldplan=c.old.verify();r=next(r for r in e if r['generator']=='V82' and r['current_native_switch'] and r['frame']>oldplan['train_end'][r['sequence']]);c.save(P/'illustration_case.json',r);pair=torch.tensor(np.array(r['pair_features'],np.float32))[None,None];query=torch.tensor(np.array(r['query_features'],np.float32))[None];scores=[]
for seed in p['seeds']:
 q=dict(seed=seed,base_reward=r['base_reward'])
 for arm,path in [('V99',c.old.OUT/'models'/f's{seed}/full.pt'),('V100',P/'models'/f's{seed}/full.pt')]:
  m,_=load(path)
  with torch.inference_mode():delta=float(m(pair,query)[0,0])
  q[arm+'_delta']=delta;q[arm+'_reward']=r['base_reward']+delta
 scores.append(q)
c.save(P/'training_case_scores.json',dict(sequence=r['sequence'],frame=r['frame'],known_negative=True,same_recorded_state=True,scores=scores,scope='Training-only recorded state; full models saw this training scene. Not closed-loop tracking or independent validation; no settings change.'));c.save(P/'bound_diagnostic.json',dict(records=len(e),base_reward_above_residual_bound=sum(r['base_reward']>2 for r in e),V82_records=sum(r['generator']=='V82' for r in e),V82_above_bound=sum(r['generator']=='V82' and r['base_reward']>2 for r in e),note='At exactly the recorded state, ±2 residual alone cannot make rewards>2 nonpositive. This does not prove global assignment/future states cannot change. Not used to tune bound.'))
