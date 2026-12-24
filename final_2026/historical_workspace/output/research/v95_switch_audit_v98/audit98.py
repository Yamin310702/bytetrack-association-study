"""Offline diagnostic only. No labels or findings alter inference/settings."""
import common98 as c
import json,csv,gzip,pickle,collections,bisect,numpy as np
from assignment import iou_matrix

def plain(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,(np.integer,np.floating,np.bool_)):return x.item()
 raise TypeError(type(x))
def main():
 p=c.verify();assert (c.OUT/'trace_complete.json').exists();cases=json.loads((c.OUT/'static_cases.json').read_text());native=list(csv.DictReader((c.parent.OUT/'tracking/external/CLEAR_matches.csv').open()));hits=collections.defaultdict(dict);hist=collections.defaultdict(list)
 for r in native:
  k=(r['sequence'],int(r['gt_id']),int(r['frame']));hits[r['variant']][k]=r;hist[r['variant'],k[:2]].append((k[2],int(r['track_id'])))
 for v in hist.values():v.sort()
 owner=c.module('v98_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;details=[];actions=[];allrows=[]
 for seq in p['selected']:
  root=c.parent.parent.verify()['data_root'];gt=np.loadtxt(c.parent.parent.a.Path(root)/'train'/seq/'gt/gt.txt',delimiter=',',ndmin=2);N=int(gt[:,0].max());gg={f:gt[gt[:,0]==f] for f in range(1,N+1)}
  with np.load(c.parent.parent.OUT/'cache'/f'{seq}.npz') as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
  frames={};history=collections.defaultdict(list)
  with gzip.open(c.OUT/'traces'/f'{seq}.pkl.gz','rb') as h:
   while True:
    try:fr=pickle.load(h)
    except EOFError:break
    frames[fr['frame']]=fr
    for e in fr['events']:history[e['track_id']].append(e)
  cache={}
  def det(f,k):return dd[off[f-1]+k]
  def own(f,k):
   if (f,k) not in cache:cache[f,k]=owner(det(f,k)[:4],gg.get(f,np.zeros((0,9))))
   return cache[f,k]
  def owners(tid,f):return [(e['frame'],own(e['frame'],e['det_index'])) for e in history[tid] if e['frame']<f][-2:]
  def edges(fr,tid,k):
   result=[]
   for st in fr['stages']:
    if tid not in st['ids'] or k not in st['indices']:continue
    i=st['ids'].index(tid);j=st['indices'].index(k);choice=next((st['indices'][jj] for ii,jj in st['pairs'] if ii==i),None);taken=next((st['ids'][ii] for ii,jj in st['pairs'] if jj==j),None);result.append(dict(stage=st['stage'],IoU=float(st['overlap'][i,j]),minimum=st['minimum'],allowed=bool(st['allowed'][i,j]),reward=float(st['reward'][i,j]) if st['reward'] is not None else None,choice_detection=choice,detection_taken_by=taken,prediction=st['predictions'][i],appearance_cos=float(st['cos'][i,j]) if st['cos'] is not None else None))
   return result
  for case in cases:
   if case['sequence']!=seq:continue
   f=case['frame'];g=case['GT'];old=case['raw_old_ID'];new=case['raw_new_ID'];fr=frames[f];pre={q['id']:q for q in fr['pre']};event=next(e for e in fr['events'] if e['track_id']==new and e['stage']!='birth');k=event['det_index'];oe=edges(fr,old,k);old_event=next((e for e in fr['events'] if e['track_id']==old),None);source=pre.get(old);alive=source is not None and source['confirmed'] and f-source['last_seen']-1<=fr['config']['max_missed'];ow=owners(new,f)
   if old==new:reason='V95_collision_alias_reset'
   elif event['stage']=='confirmation':reason='new_track_confirmation_after_prior_ID_loss'
   elif len(ow)==2 and all(w==g for ff,w in ow):reason='new_raw_ID_already_observed_target_GT'
   elif len(ow)==2 and ow[0][1] is not None and ow[0][1]==ow[1][1] and ow[0][1]!=g:reason='confirmed_source_handoff_from_other_GT'
   else:reason='mixed_or_unknown_new_source_history'
   if old==new:block='alias_reset_not_raw_matching_failure'
   elif not alive:block='old_raw_source_expired_or_absent'
   elif old_event and old_event['det_index']!=k:block='old_raw_source_used_another_detection'
   elif any(e['allowed'] and e['reward'] is not None and e['reward']>0 for e in oe):block='positive_edge_lost_global_assignment'
   elif any(e['allowed'] for e in oe):block='original_reward_nonpositive'
   elif oe:block='IoU_gate_rejected'
   elif det(f,k)[4]<fr['config']['high'] and f-source['last_seen']-1>fr['config']['low_recovery_gap']:block='low_score_recovery_gap_ineligible'
   else:block='not_in_same_stage_candidate_pool'
   anomaly=[]
   for e in history[old]:
    if case['previous_frame']<e['frame']<=f:
     w=own(e['frame'],e['det_index'])
     if w is not None and w!=g:anomaly.append(dict(frame=e['frame'],owner=w,stage=e['stage'],det_index=e['det_index']));break
   row={**{kk:v for kk,v in case.items() if kk not in ['recent_actions','recent_collisions']},'stage':event['stage'],'det_index':k,'score':float(det(f,k)[4]),'current_unique_owner':own(f,k),'reason':reason,'old_source_blocker':block,'old_source_alive':alive,'old_source_last_seen':source['last_seen'] if source else None,'first_known_foreign_observation_after_anchor':anomaly[0] if anomaly else None};allrows.append(row);target=gt[(gt[:,0]==f)&(gt[:,1]==g)][0,2:6].copy();target[2:]+=target[:2];details.append(dict(case=row,old_source_pre=source,new_source_pre=pre.get(new),old_source_edges=oe,new_source_edges=edges(fr,new,k),old_source_current_event=old_event,old_source_last_two_owners=owners(old,f),new_source_last_two_owners=ow,GT_box=target,current_detection=det(f,k),recent_actions=case['recent_actions'],recent_collisions=case['recent_collisions']))
  trace=json.loads((c.parent.parent.OUT/'decisions'/f'{seq}.json').read_text())
  for act in trace['actions']:
   f=act['frame'];q=next(x for x in frames[f]['queries'] if x['new_ID']==act['new_ID']);candidate=next(x for x in q['candidates'] if x['old_ID']==act['old_ID']);nw=[own(ff,k) for ff,k in q['new_refs']];src=[own(ff,k) for ff,k in candidate['high_refs']];target=nw[0] if len(nw)==2 and nw[0] is not None and nw[0]==nw[1] else None;sg=src[0] if len(src)==2 and src[0] is not None and src[0]==src[1] else None;known_history=[own(e['frame'],e['det_index']) for e in history[act['old_ID']] if candidate['high_refs'][0][0]<=e['frame']<f];prior=hist[f'V95_s{act["seed"]}',(seq,target)] if target is not None else [];prior=[x for x in prior if x[0]<q['birth']];previous=prior[-1] if prior else None
   if target is not None and sg is not None and target!=sg:label='known_different_person_memory'
   elif len(nw)==2 and None not in nw and nw[0]!=nw[1]:label='known_mixed_new_track'
   elif len(src)==2 and None not in src and src[0]!=src[1]:label='known_mixed_source_high_memory'
   elif target is not None and any(x is not None and x!=target for x in known_history):label='known_source_history_conflict'
   elif target is not None and sg==target and previous is not None and previous[1]!=act['old_ID']:label='same_person_but_not_previous_native_identity'
   elif target is not None and sg==target and previous is not None and previous[1]==act['old_ID']:label='strict_previous_identity_relink'
   else:label='unknown_or_insufficient_prior_evidence'
   x=candidate['x'];actions.append(dict(sequence=seq,**act,new_pair_owners=nw,source_high_owners=src,previous_target_native_match=previous,label=label,prediction_IoU=float(x[8]),min_EMA_cos=float(x[2]),new_pair_cos=float(x[7]),source_high_consistency=float(x[6]),new_refs=q['new_refs'],source_high_refs=candidate['high_refs']))
 summary=[];stat=json.loads((c.OUT/'static_summary.json').read_text())
 for st in stat:
  seed=int(st['method'].split('s')[-1]);rr=[r for r in allrows if r['seed']==seed];aa=[r for r in actions if r['seed']==seed];summary.append({**st,'reasons':dict(collections.Counter(r['reason'] for r in rr)),'blockers':dict(collections.Counter(r['old_source_blocker'] for r in rr)),'stable_anchor_blockers':dict(collections.Counter(r['old_source_blocker'] for r in rr if r['official_stable_across_anchor'])),'accepted_action_labels':dict(collections.Counter(r['label'] for r in aa)),'current_crop_owner_unknown':sum(r['current_unique_owner'] is None for r in rr)})
 c.save(c.OUT/'audit_summary.json',dict(per_seed=summary,unique_extra_event_keys=len({(r['sequence'],r['GT'],r['frame']) for r in allrows}),seed_case_rows=len(allrows),unique_V95_only_event_keys=len({(r['sequence'],r['GT'],r['frame']) for r in allrows if not r['V82_switch_same_event']}),no_tuning=True,scope=p['scope']));(c.OUT/'case_evidence.json').write_text(json.dumps(details,default=plain,indent=2));(c.OUT/'accepted_action_audit.json').write_text(json.dumps(actions,default=plain,indent=2));c.write(c.OUT/'extra_IDSW_cases.csv',[{k:json.dumps(v,default=plain) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in allrows]);print(json.dumps(summary,indent=2));c.verify()
if __name__=='__main__':main()
