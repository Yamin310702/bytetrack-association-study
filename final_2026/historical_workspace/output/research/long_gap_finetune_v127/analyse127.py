"""Predeclared all-seed/all-scene safety selection; descriptive offline action audit."""
import common127 as c
import json,csv,pickle,collections
import numpy as np
def main():
 p=c.verify();rows=list(csv.DictReader(open(c.OUT/'tracking/train/metrics.csv')));index={(r['variant'],r['sequence']):r for r in rows};delta=[];checks=[]
 for rule in ['e010','e020','e030','best_loss']:
  failures=[]
  for seed in p['seeds']:
   for seq in p['scenes']+['COMBINED_SEQ']:
    a=index[f'V95_s{seed}',seq];b=index[f'{rule}_s{seed}',seq];d={k:float(b[k])-float(a[k]) for k in ['FN','FP','IDSW','IDF1','HOTA','Frag']};delta.append(dict(rule=rule,seed=seed,sequence=seq,**{'delta_'+k:v for k,v in d.items()}))
    if d['FN']>0 or d['IDSW']>0 or d['IDF1']< -1e-9:failures.append(dict(seed=seed,scene=seq,delta=d))
  primary=next(d for d in delta if d['rule']==rule and d['seed']==p['primary_seed'] and d['sequence']=='COMBINED_SEQ');strict=primary['delta_IDSW']<0;checks.append(dict(rule=rule,passes=not failures and strict,failures=failures,strict_primary_IDSW_lower=strict,primary_delta=primary))
 good=[r for r in checks if r['passes']];order=['e010','e020','e030','best_loss']
 selected=min(good,key=lambda r:(r['primary_delta']['delta_IDSW'],-min(d['delta_IDF1'] for d in delta if d['rule']==r['rule']),order.index(r['rule'])))['rule'] if good else None
 c.write(c.OUT/'deltas.csv',delta);c.save(c.OUT/'selection.json',dict(selected_rule=selected,retain_V95=selected is None,checks=checks,no_protected_scene_access=True,not_independent_validation=True))
 examples=pickle.load(open(c.OUT/'examples.pkl','rb'));labels={(r['scene'],r['frame'],r['new_ID'],view):r for r in examples for view in [r['view']]};audits=[];changes=[]
 for seed in p['seeds']:
  for seq in p['scenes']:
   actions={arm:json.loads((c.OUT/'actions'/arm/f'{seq}.json').read_text()) for arm in ['V95','retention_2s','e010','e020','e030']}
   baseline={(a['frame'],a['new_ID'],a['old_ID']) for a in actions['V95']['actions'] if a['seed']==seed}
   for arm,logs in actions.items():
    aa=[a for a in logs['actions'] if a['seed']==seed];counts=collections.Counter();keys=set()
    for a in aa:
     key=a['frame'],a['new_ID'],a['old_ID'];keys.add(key);r=labels[seq,a['frame'],a['new_ID'],'stock' if arm=='V95' else 'extended'];j=r['candidate_IDs'].index(a['old_ID']);y=int(r['labels'][j]);counts[{1:'verified_correct',0:'known_unsafe',-1:'unknown'}[y]]+=1
     if arm!='V95' and key not in baseline:changes.append(dict(seed=seed,scene=seq,arm=arm,change='added',frame=a['frame'],new_ID=a['new_ID'],old_ID=a['old_ID'],label=y,reason=r['reasons'][j],gap_frames=int(r['gap_frames'][j]),advantage=a['advantage']))
    for f,n,o in baseline-keys:
     if arm=='V95':continue
     r=labels[seq,f,n,'stock'];j=r['candidate_IDs'].index(o);changes.append(dict(seed=seed,scene=seq,arm=arm,change='removed',frame=f,new_ID=n,old_ID=o,label=int(r['labels'][j]),reason=r['reasons'][j],gap_frames=int(r['gap_frames'][j]),advantage=None))
    audits.append(dict(seed=seed,scene=seq,arm=arm,actions=len(aa),verified_correct=counts['verified_correct'],known_unsafe=counts['known_unsafe'],unknown=counts['unknown'],collision_guard_events=sum(a['seed']==seed for a in logs['collisions'])))
 c.write(c.OUT/'action_audit.csv',audits);c.write(c.OUT/'changed_actions.csv',changes)
 rr=[r for r in examples if r['view']=='extended'];lp=[r for r in rr if ((r['labels']==1)&r['long_mask']).any()]
 c.save(c.OUT/'data_interpretation.json',dict(unique_natural_queries=len(rr),paired_feature_views=len(examples),long_positive_pairs=sum(int(((r['labels']==1)&r['long_mask']).sum()) for r in rr),long_positive_queries=len(lp),long_positive_scene_person_keys=len({(r['scene'],r['target_GT']) for r in lp}),long_known_negative_pairs=sum(int(((r['labels']==0)&r['long_mask']).sum()) for r in rr),long_unknown_pairs=sum(int(((r['labels']<0)&r['long_mask']).sum()) for r in rr),long_hard_negative_pairs=sum(int((r['hard_negative']&r['long_mask']).sum()) for r in rr),all_eligible_hard_negative_pairs=sum(int((r['hard_negative']&r['allowed']).sum()) for r in rr),all_long_actions_by_seed_not_independent=True))
 print(json.dumps(dict(selected=selected,failures={r['rule']:r['failures'] for r in checks}),indent=2))
if __name__=='__main__':main()
