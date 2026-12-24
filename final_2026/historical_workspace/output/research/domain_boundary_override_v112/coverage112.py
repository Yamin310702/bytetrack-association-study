"""Unique-case counts, separating confirmed identity negatives from policy-risk targets."""
import common112 as c
import json,pickle,collections
p=c.verify();new=pickle.load((c.OUT/'examples.pkl').open('rb'));old=pickle.load((c.parent.OUT/'examples.pkl').open('rb'));identity={r['case']:r for r in pickle.load((c.OUT/'identity_examples.pkl').open('rb'))}
def inventory(rows):
 buckets=collections.defaultdict(set);examples={}
 for r in rows:
  for j,oldid in enumerate(r['candidate_IDs']):
   if not r['eligible'][j]:continue
   key=(r['scene'],r['frame'],r['new_ID'],oldid);episode=(r['scene'],r.get('original_confirmation',r['frame']),r['new_ID'],oldid);base=float(r['pair'][j,26]);reward=float(r['pair'][j,27]);different=r['identity_reasons'][j]=='different_person';boundary=(-1<=base<=0) or reward>0
   if r['labels'][j]==1:buckets['safe_override_keys'].add(key);buckets['safe_override_episode_pairs'].add(episode)
   if r['labels'][j]==0:buckets['negative_action_keys'].add(key)
   if different:buckets['confirmed_different_person_keys'].add(key)
   if different and boundary:
    buckets['confirmed_boundary_different_person_keys'].add(key);buckets['confirmed_boundary_episode_pairs'].add(episode);examples[key]=dict(scene=key[0],frame=key[1],new_ID=key[2],old_ID=key[3],V95_margin=base,V108_margin=reward,also_policy_intent=bool(r['future_preservation_risks'][j]),temporal_age=r.get('temporal_age',0),original_confirmation=r.get('original_confirmation',r['frame']))
   if different and reward>0:buckets['confirmed_wrong_V108_override_keys'].add(key);buckets['positive_V108_impostor_episode_pairs'].add(episode)
   if r['future_preservation_risks'][j]:buckets['policy_preservation_intent_keys'].add(key)
 positive={(k[0],identity[f'{k[0]}:{k[1]}:{k[2]}']['target_GT']) for k in buckets['safe_override_keys']};counts={k:len(v) for k,v in buckets.items()};counts['safe_scene_GT_keys']=len(positive);return counts,examples
oc,oe=inventory(old);nc,ne=inventory(new);added=[r for k,r in sorted(ne.items()) if k not in oe];safe_queries={r['case'] for r in new if ((r['labels']==1)&r['eligible']).any()};c.save(c.OUT/'unique_coverage.json',dict(old=oc,expanded=nc,boundary_rule='eligible originalV95rejected and (V95margin>=-1 or V108reward>0), confirmed different_person GT. Width1 derives from originalV108maximum residual advantage shift. Intent overlaps reported,notadded. Temporal positive-reward candidates are hypothetical,not executed re-links;episode pairs counted separately.',new_confirmed_boundary_examples=added,unique_safe_queries=len(safe_queries)));print(json.dumps(dict(old=oc,expanded=nc,added_boundary_cases=added),indent=2));c.verify()
