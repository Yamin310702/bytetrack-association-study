"""Offline GT evidence; never feeds training or inference."""
import common104 as c
import csv,json,collections,bisect,numpy as np

def main():
 p=c.verify();owner=c.module('owner104',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;native=list(csv.DictReader((c.a.OUT/'tracking/external/CLEAR_matches.csv').open()));rawhist=collections.defaultdict(list)
 for r in native:
  if r['variant']=='V82':rawhist[r['sequence'],int(r['gt_id'])].append((int(r['frame']),int(r['track_id'])))
 for r in rawhist.values():r.sort()
 details=[];results=[];events=[];checks=[]
 for t in p['targets']:
  seq=t['sequence'];seed=t['seed'];phase=t['phase'];groot=c.Path(c.a.V96.verify()['data_root'])/'train'/seq;gt=np.loadtxt(groot/'gt/gt.txt',delimiter=',',ndmin=2);N=int(gt[:,0].max());gg={f:gt[gt[:,0]==f] for f in range(1,N+1)}
  with np.load(c.a.cache('external',seq)) as z:off=z['offsets'].copy();d=z['boxes'].copy()
  memo={}
  def own(ref):
   f,k=ref
   if (f,k) not in memo:memo[f,k]=owner(d[off[f-1]+k,:4],gg[f])
   return memo[f,k]
  queries=json.loads((c.OUT/f'{phase}_queries.json').read_text());byq={(r['method'],r['frame'],r['new_ID']):r for r in queries};actions=json.loads((c.OUT/f'{phase}_actions_collisions.json').read_text());metrics=list(csv.DictReader((c.OUT/f'tracking/{phase}/metrics.csv').open()));by={r['variant']:r for r in metrics if r['sequence']==seq};base=by['V103'];ref=by['V95']
  for method,r in by.items():
   delta={k:float(r[k])-float(base[k]) for k in ['FN','FP','IDSW','IDF1','HOTA','IDTP','IDFP','IDFN']};delta_ref={k:float(r[k])-float(ref[k]) for k in ['FN','IDSW','IDF1','HOTA','IDTP']};results.append(dict(phase=phase,method=method,**{k:float(r[k]) for k in ['FN','IDSW','IDF1','HOTA','IDTP','IDFP','IDFN']},delta_vs_V103=delta,delta_vs_V95=delta_ref,overrides=actions[method]['overrides']))
  for diff in t['differences']:
   f=diff['frame'];new=diff['new_ID'];a=byq['V95',f,new];b=byq['V103',f,new];nw=[own(ref) for ref in b['new_refs']];target=nw[0] if nw[0] is not None and nw[0]==nw[1] else None;past=rawhist[seq,target] if target is not None else [];ix=bisect.bisect_left(past,(b['birth'],-1));prior=past[ix-1] if ix else None;candidateIDs=sorted({v for v in [diff['V95'],diff['V103']] if v is not None});cs=[]
   for old in candidateIDs:
    ca=next((r for r in a['candidates'] if r['old_ID']==old),None);cb=next((r for r in b['candidates'] if r['old_ID']==old),None);cand=cb or ca;hh=[own(ref) for ref in cand['high_refs']];sg=hh[0] if len(hh)==2 and hh[0] is not None and hh[0]==hh[1] else None;recent=[(ref[0],own(ref)) for ref in cand['recent_refs']];conflict=sg is not None and any(g is not None and g!=sg for ff,g in recent)
    if target is None or sg is None:label='unknown_or_mixed_crop_ownership'
    elif conflict:label='known_source_history_conflict'
    elif target!=sg:label='known_different_person_memory'
    elif prior is None:label='same_person_without_verified_prior'
    elif old!=prior[1]:label='same_person_but_wrong_prior_rawID'
    else:label='strict_same_person_prior_rawID'
    cs.append(dict(old_ID=old,source_high_owners=hh,source_high_refs=cand['high_refs'],recent_owners=recent,label=label,V95_advantage=ca['advantage'] if ca else None,V103_advantage=cb['advantage'] if cb else None,V95_alias_allowed=ca['alias_allowed'] if ca else None,V103_alias_allowed=cb['alias_allowed'] if cb else None,structural_allowed=cand['structurally_allowed'],min_EMA_cos=cand['x'][2],new_pair_cos=cand['x'][7],prediction_IoU=cand['x'][8],gap_seconds=cand['x'][15]))
   details.append(dict(phase=phase,sequence=seq,seed=seed,**diff,birth=b['birth'],new_refs=b['new_refs'],new_owners=nw,target_GT=target,prior_native_raw_match_before_birth=prior,V95_aliases_before=a['aliases_before'],V103_aliases_before=b['aliases_before'],candidates=cs))
  matches=list(csv.DictReader((c.OUT/f'tracking/{phase}/CLEAR_matches.csv').open()));lookup=collections.defaultdict(dict)
  for r in matches:lookup[r['variant']][int(r['frame']),int(r['gt_id'])]=r
  orig={k for k,r in lookup['V95'].items() if r['IDSW']=='True'};newset={k for k,r in lookup['V103'].items() if r['IDSW']=='True'}
  for k in sorted(newset-orig):
   f,g=k;prev=[(ff,int(r['track_id'])) for (ff,ggg),r in lookup['V103'].items() if ggg==g and ff<f];previous=max(prev) if prev else None;removed_by=[method for method in by if method not in ['V95','V103'] and not (lookup[method].get(k,{}).get('IDSW')=='True')];events.append(dict(phase=phase,frame=f,GT=g,V103_current_ID=int(lookup['V103'][k]['track_id']),V103_previous=previous,V95_current_ID=int(lookup['V95'][k]['track_id']) if k in lookup['V95'] else None,interventions_where_switch_absent=removed_by))
  root=c.OUT/f'tracking/{phase}/MOT17/trackers';equal={method:(root/f'{method}/data/{seq}.txt').read_bytes()==(root/f'V95/data/{seq}.txt').read_bytes() for method in by};checks.append(dict(phase=phase,V95_byte_exact_methods=[k for k,v in equal.items() if v],introduced_switches=sorted(newset-orig),removed_switches=sorted(orig-newset)))
 c.save(c.OUT/'decision_GT_evidence.json',details);c.save(c.OUT/'intervention_metrics.json',results);c.save(c.OUT/'extra_switch_evidence.json',events);c.save(c.OUT/'causal_checks.json',checks);print(json.dumps(details,indent=2));print(json.dumps(events,indent=2));c.verify()
if __name__=='__main__':main()
