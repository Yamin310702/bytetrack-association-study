"""Descriptive analysis of the prespecified pilot; never selects a new setting."""
import common88 as a
import csv,json,collections,numpy as np
def read(p):return list(csv.DictReader(p.open()))
def main():
 p=a.verify();root=a.OUT/'tracking/validation';metrics=read(root/'combined_metrics.csv');by={r['variant']:r for r in metrics};keys=['IDSW','FN','FP','Frag','IDF1','HOTA'];comp=[]
 for candidate in by:
  if candidate=='V82':continue
  refs=['V82']+([candidate.replace('joint_','frozen_motion_')] if candidate.startswith('joint_') else [])
  for ref in refs:comp.append(dict(candidate=candidate,reference=ref,**{'delta_'+k:float(by[candidate][k])-float(by[ref][k]) for k in keys}))
 a.write(a.OUT/'comparisons.csv',comp)
 ep=read(a.OUT/'occlusion_episodes.csv');epby={(r['method'],r['episode']):r for r in ep};ids=sorted({r['episode'] for r in ep});recovery=[]
 for cc in comp:
  cand,ref=cc['candidate'],cc['reference'];pairs=[(epby[ref,e],epby[cand,e]) for e in ids];common=[(x,y) for x,y in pairs if x['old_ID'] and y['old_ID']];flag=lambda r,k:r[k]=='True';recovery.append(dict(candidate=cand,reference=ref,all_GT_episodes=len(pairs),common_anchor=len(common),reference_safe_common=sum(flag(x,'safe_same') for x,y in common),candidate_safe_common=sum(flag(y,'safe_same') for x,y in common),improved_common=sum(not flag(x,'safe_same') and flag(y,'safe_same') for x,y in common),regressed_common=sum(flag(x,'safe_same') and not flag(y,'safe_same') for x,y in common),new_handoff_common=sum(not flag(x,'old_ID_handoff') and flag(y,'old_ID_handoff') for x,y in common),removed_handoff_common=sum(flag(x,'old_ID_handoff') and not flag(y,'old_ID_handoff') for x,y in common),reference_safe_all=sum(flag(x,'safe_same') for x,y in pairs),candidate_safe_all=sum(flag(y,'safe_same') for x,y in pairs),reference_anchored_candidate_not=sum(bool(x['old_ID']) and not y['old_ID'] for x,y in pairs)))
 a.write(a.OUT/'recovery_comparisons.csv',recovery)
 trans=a.module('v88_track_GT_transitions',a.ROOT/'recovery_gap_v85/transitions85.py').measure(root,p['boundaries']);a.write(a.OUT/'track_GT_transitions.csv',trans);counts=collections.Counter(r['method'] for r in trans)
 aggregates=[]
 for mode in p['modes']:
  rr=[by[f'{mode}_s{s}'] for s in p['seeds']];aggregates.append(dict(mode=mode,**{k:dict(mean=float(np.mean([float(r[k]) for r in rr])),min=min(float(r[k]) for r in rr),max=max(float(r[k]) for r in rr)) for k in keys}))
 a.save(a.OUT/'analysis.json',dict(combined=metrics,comparisons=comp,recovery=recovery,track_GT_transition_counts=dict(counts),seed_aggregates=aggregates,seed_means_are_descriptive_not_ensemble=True,not_statistical_significance=True,no_external_evaluation=True))
 print(json.dumps(dict(combined=metrics,recovery=recovery,track_GT_transition_counts=dict(counts)),indent=2),flush=True)
if __name__=='__main__':main()
