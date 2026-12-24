"""Only clean GT-consistent long-gap positives and known hard negatives are trained."""
import common131 as c
import numpy as np,pickle,json,collections
def main():
 p=c.verify();lock=json.loads((c.OUT/'feature_lock.json').read_text())
 for r in lock['files']:assert c.sha(r['path'])==r['sha256']
 owner=c.data.parent.data.module('probeowner131',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;rows=[];summary=[];audit=[]
 for inp in p['inputs']:
  seq=inp['scene'];gt=np.loadtxt(next(r['path'] for r in p['GT'] if r['scene']==seq),delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,inp['frames']+1)}
  with np.load(inp['cache']) as z:dd=z['boxes'].copy();off=z['offsets'].copy()
  memo={}
  def own(ref):
   f,k=ref
   if (f,k) not in memo:memo[f,k]=owner(dd[off[f-1]+k,:4],gg[f])
   return memo[f,k]
  groups=collections.defaultdict(list);counts=collections.Counter()
  for q in c.probes(seq):
   target=[own(r) for r in q['new_refs']]
   if target[0] is None or target[0]!=target[1]:counts['unknown_target']+=1;continue
   target=target[0];yy=[];reason=[]
   for refs,hi in zip(q['source_refs'],q['high_refs']):
    values=[own(r) for r in refs+hi];known={x for x in values if x is not None}
    if len(known)>=2:y=0;rs='known_mixed_source'
    elif len(values)>=2 and all(x is not None for x in values) and len(known)==1:y=int(next(iter(known))==target);rs='clean_same_person' if y==1 else 'clean_different_person'
    else:y=-1;rs='unknown_source'
    yy.append(y);reason.append(rs)
   y=np.array(yy,np.int64);pos=np.flatnonzero((y==1)&q['allowed'])
   if not len(pos):counts['no_clean_positive']+=1;continue
   positive=min(pos,key=lambda j:(-q['pair'][j,25],q['candidates'][j]['old_ID']));neg=sorted(np.flatnonzero((y==0)&q['allowed']),key=lambda j:-float(q['pair'][j,2]))[:p['collection']['negative_candidates_per_probe']];selected=np.full(len(y),-1,np.int64);selected[positive]=1;selected[neg]=0;hard=selected==0
   row=dict(q,labels=selected,reasons=reason,hard_negative=hard,supervised=False,positive=True,target_GT=target,candidate_IDs=[r['old_ID'] for r in q['candidates']],source_conflict=np.array([int(rs=='known_mixed_source') if rs!='unknown_source' else -1 for rs in reason]));groups[q['gap_seconds']].append(row);counts['eligible_positive_probes']+=1
  kept=[]
  for seconds,rr in groups.items():
   perperson=collections.Counter();chosen=[]
   for r in sorted(rr,key=lambda r:r['priority']):
    if perperson[r['target_GT']]>=p['collection']['positive_cap_per_GT_per_gap']:continue
    chosen.append(r);perperson[r['target_GT']]+=1
    if len(chosen)>=p['collection']['positive_cap_per_scene_per_gap']:break
   kept+=chosen
  rows+=kept;summary.append(dict(scene=seq,retained_positive_probes=len(kept),positive_pairs=sum(int((r['labels']==1).sum()) for r in kept),hard_negative_pairs=sum(int((r['labels']==0).sum()) for r in kept),unique_GT_people=len({r['target_GT'] for r in kept}),gap_1s=sum(r['gap_seconds']==1 for r in kept),gap_15s=sum(r['gap_seconds']==1.5 for r in kept),gap_2s=sum(r['gap_seconds']==2 for r in kept),unknown_target=counts['unknown_target'],no_clean_positive=counts['no_clean_positive'],eligible_positive_probes=counts['eligible_positive_probes']));print('LABEL',summary[-1],flush=True)
 with (c.OUT/'probe_examples.pkl').open('wb') as h:pickle.dump(rows,h,protocol=5)
 c.write(c.OUT/'probe_summary.csv',summary);c.save(c.OUT/'probe_data_lock.json',dict(path=str(c.OUT/'probe_examples.pkl'),sha256=c.sha(c.OUT/'probe_examples.pkl'),summary=summary,positive_probe_queries=len(rows),scene_GT_person_keys=len({(r['scene'],r['target_GT']) for r in rows}),augmentation_not_natural_episodes=True))
if __name__=='__main__':main()
