"""Offline two-axis classification of extra CLEAR switch events with intervention support."""
import common107 as c
import json,csv,collections,bisect,numpy as np

def main():
 p=c.verify();owner=c.module('owner107',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;parent=list(csv.DictReader((c.a.OUT/'tracking/external/CLEAR_matches.csv').open()));rawpast=collections.defaultdict(list)
 for r in parent:
  if r['variant']=='V82':rawpast[r['sequence'],int(r['gt_id'])].append((int(r['frame']),int(r['track_id'])))
 for rr in rawpast.values():rr.sort()
 pa=json.loads((c.a.OUT/'external_action_GT_audit.json').read_text());paidx={(r['scene'],r['method'],r['frame'],r['new_ID'],r['old_ID']):r for r in pa};events=[];summaries=[];variants=[];allactionevidence=[]
 for t in p['targets']:
  seq=t['sequence'];seed=t['seed'];phase=t['phase'];rows=list(csv.DictReader((c.OUT/f'tracking/{phase}/metrics.csv').open()));by={r['variant']:r for r in rows if r['sequence']==seq};matches=list(csv.DictReader((c.OUT/f'tracking/{phase}/CLEAR_matches.csv').open()));hits=collections.defaultdict(dict);times=collections.defaultdict(list);switches=collections.defaultdict(set)
  for r in matches:
   key=(int(r['frame']),int(r['gt_id']));hits[r['variant']][key]=r;times[r['variant'],key[1]].append((key[0],int(r['track_id'])));
   if r['IDSW']=='True':switches[r['variant']].add(key)
  for rr in times.values():rr.sort()
  logs=json.loads((c.OUT/f'{phase}_decisions.json').read_text());querylog=json.loads((c.OUT/f'{phase}_queries.json').read_text());qmap={(r.get('method','V106'),r['stage'],r['frame'],r['new_ID']):r for r in querylog};mapping={r['frame']:r for r in json.loads((c.OUT/f'{phase}_raw_mapping.json').read_text())};root=c.Path(c.a.a.a.V96.verify()['data_root'])/'train'/seq;gt=np.loadtxt(root/'gt/gt.txt',delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,int(gt[:,0].max())+1)}
  with np.load(c.a.a.a.cache('external',seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy()
  cache={}
  def own(ref):
   f,k=ref
   if (f,k) not in cache:cache[f,k]=owner(dd[off[f-1]+k,:4],gg[f])
   return cache[f,k]
  acts=[]
  for a in logs['V106']['pending']:
   r=paidx[seq,f'raw_s{seed}',a['frame'],a['new_ID'],a['old_ID']];acts.append(dict(**a,stage='pending',semantic_label=r['semantic_label'],new_owners=r['new_owners'],source_high_owners=r['source_high_owners'],new_refs=r['new_refs'],source_high_refs=r['source_high_refs']))
  for a in logs['V106']['immediate']:
   q=qmap['V106','immediate',a['frame'],a['new_ID']];cand=next(r for r in q['candidates'] if r['old_ID']==a['old_ID']);nw=[own(z) for z in q['new_refs']];hh=[own(z) for z in cand['high_refs']];tar=nw[0] if len(nw)==2 and nw[0] is not None and nw[0]==nw[1] else None;src=hh[0] if len(hh)==2 and hh[0] is not None and hh[0]==hh[1] else None;conflict=src is not None and any(own(z) not in [None,src] for z in cand['recent_refs']);past=rawpast[seq,tar] if tar is not None else [];ix=bisect.bisect_left(past,(q['birth'],-1));prior=past[ix-1][1] if ix else None
   if tar is None or src is None:label='unknown_or_mixed'
   elif conflict:label='known_source_history_conflict'
   elif tar!=src:label='known_different_person'
   elif prior is None:label='same_person_no_verified_prior'
   elif prior!=a['old_ID']:label='same_person_wrong_prior_rawID'
   else:label='same_person_prior_rawID'
   acts.append(dict(**a,stage='immediate',semantic_label=label,new_owners=nw,source_high_owners=hh,new_refs=q['new_refs'],source_high_refs=cand['high_refs']))
  allactionevidence.extend({**a,'sequence':seq,'seed':seed} for a in acts);origins={a['new_ID']:a for a in acts};collisions=logs['V106']['immediate_collisions']+logs['V106']['pending_collisions'];introduced=sorted(switches['V106']-switches['V95']);removed=sorted(switches['V95']-switches['V106']);local=[]
  def rawid(method,f,tid):
   m=mapping[f];key='V106_ids' if method=='V106' else 'V95_ids';return m['raw_ids'][m[key].index(tid)]
  for f,g in introduced:
   hit=hits['V106'][f,g];cur=int(hit['track_id']);raw=rawid('V106',f,cur);prior=[v for v in times['V106',g] if v[0]<f];previous=prior[-1] if prior else None;prevraw=rawid('V106',previous[0],previous[1]) if previous else None;action=next((a for a in acts if a['stage']=='pending' and a['frame']==f and a['new_ID']==raw and a['old_ID']==cur),None);collision=next((a for a in collisions if a['frame']==f and a['new_ID']==raw and previous and a['old_ID']==previous[1]),None);same_raw=bool(previous and prevraw==raw);mechanism='downstream_alias_or_native_assignment_effect';semantic='not_direct_commit';origin=None;blocking=[];q=qmap.get(('V106','immediate',f,raw));refq=qmap.get(('V95','immediate',f,raw))
   if action and previous and previous[1]==raw:
    mechanism='direct_delayed_ID_change';semantic=action['semantic_label'];origin=action
   elif collision:
    mechanism='collision_alias_reset';origin=origins.get(raw)
   elif q is not None and refq is not None and q['chosen']!=refq['chosen']:
    want=refq['chosen'];cand=next((r for r in q['candidates'] if r['old_ID']==want),None);al={int(k):v for k,v in q['aliases_before'].items()};blockers=[]
    if want is not None:
     if want in al:blockers.append(want)
     blockers +=[k for k,v in al.items() if v==want]
    blocking=[origins[k] for k in set(blockers) if k in origins];mechanism='blocked_or_changed_immediate_relink'
    if cand and not cand['alias_allowed'] and blocking:mechanism='V95_immediate_relink_blocked_by_alias'
   elif cur!=raw and raw in origins:
    mechanism='later_native_switch_under_existing_alias';origin=origins[raw]
   elif previous and previous[1]!=prevraw and prevraw in origins:
    mechanism='transition_from_previous_alias';origin=origins[prevraw]
   supporting=[]
   for name,r in by.items():
    if not name.startswith('drop_') or (f,g) in switches[name]:continue
    dropped=logs[name]['dropped'][0];assert dropped['frame']<=f,(phase,name,f,'noncausal native event difference');a=next(a for a in acts if a['stage']=='pending' and (a['frame'],a['new_ID'],a['old_ID'])==(dropped['frame'],dropped['new_ID'],dropped['old_ID']));newkeys=switches[name]-switches['V106'];supporting.append(dict(method=name,frame=a['frame'],new_ID=a['new_ID'],old_ID=a['old_ID'],semantic_label=a['semantic_label'],net_delta_IDSW_vs_V106=int(float(r['IDSW'])-float(by['V106']['IDSW'])),delta_IDF1_vs_V106=float(r['IDF1'])-float(by['V106']['IDF1']),new_same_GT_switch_frames=sorted(ff for ff,ggg in newkeys if ggg==g)))
   row=dict(sequence=seq,seed=seed,phase=phase,frame=f,GT=g,V106_ID=cur,V106_raw_ID=raw,previous_native_match=previous,previous_raw_ID=prevraw,same_raw_track=same_raw,mechanism=mechanism,direct_semantic_label=semantic,origin_action=origin,alias_blocking_actions=blocking,V95_chosen=refq['chosen'] if refq else None,V106_immediate_chosen=q['chosen'] if q else None,direct_pending_action=action,collision=collision,single_drop_support=supporting,wrong_person_drop_dependency=any(r['semantic_label']=='known_different_person' for r in supporting),correct_prior_drop_dependency=any(r['semantic_label']=='same_person_prior_rawID' for r in supporting),unknown_drop_dependency=any(r['semantic_label']=='unknown_or_mixed' for r in supporting));events.append(row);local.append(row)
  summaries.append(dict(sequence=seq,seed=seed,introduced=len(introduced),removed=len(removed),net=len(introduced)-len(removed),mechanisms=dict(collections.Counter(r['mechanism'] for r in local)),direct_semantics=dict(collections.Counter(r['direct_semantic_label'] for r in local if r['mechanism']=='direct_delayed_ID_change')),wrong_person_single_drop_dependent=sum(r['wrong_person_drop_dependency'] for r in local),no_single_drop_support=sum(not r['single_drop_support'] for r in local)))
  for name,r in by.items():variants.append(dict(phase=phase,sequence=seq,seed=seed,method=name,**{k:float(r[k]) for k in ['IDSW','FN','IDF1','HOTA']},delta_IDSW_vs_V106=float(r['IDSW'])-float(by['V106']['IDSW']),delta_IDF1_vs_V106=float(r['IDF1'])-float(by['V106']['IDF1']),dropped=logs.get(name,{}).get('dropped',[]),removed_V106_event_keys=sorted(switches['V106']-switches[name]),introduced_vs_V106_event_keys=sorted(switches[name]-switches['V106'])))
 totals=[]
 for seed in sorted({r['seed'] for r in events}):
  rr=[r for r in events if r['seed']==seed];ss=[r for r in summaries if r['seed']==seed];totals.append(dict(seed=seed,introduced=sum(r['introduced'] for r in ss),removed=sum(r['removed'] for r in ss),net=sum(r['net'] for r in ss),mechanisms=dict(collections.Counter(r['mechanism'] for r in rr)),direct_semantics=dict(collections.Counter(r['direct_semantic_label'] for r in rr if r['mechanism']=='direct_delayed_ID_change')),wrong_person_single_drop_dependent=sum(r['wrong_person_drop_dependency'] for r in rr),no_single_drop_support=sum(not r['single_drop_support'] for r in rr)))
 c.save(c.OUT/'extra_switch_evidence.json',events);c.save(c.OUT/'switch_summary.json',dict(per_scene=summaries,per_seed=totals,unique_extra_GT_frames=len({(r['sequence'],r['frame'],r['GT']) for r in events}),seed_event_rows=len(events),all_mechanisms=dict(collections.Counter(r['mechanism'] for r in events)),direct_semantics=dict(collections.Counter(r['direct_semantic_label'] for r in events if r['mechanism']=='direct_delayed_ID_change')),note='Direct semantic categories partition direct commits only. Causal dependencies overlap and cannotbeadded. Eventdisappearance maymove/errorselsewhere;usefullnative metricdeltas. No GT-assisted interventionisanewdeployablemodel.'));c.save(c.OUT/'all_action_GT_evidence.json',allactionevidence);c.save(c.OUT/'intervention_effects.json',variants);c.write(c.OUT/'extra_switch_cases.csv',[{k:json.dumps(v) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()} for r in events]);print(json.dumps(totals,indent=2));c.verify()
if __name__=='__main__':main()
