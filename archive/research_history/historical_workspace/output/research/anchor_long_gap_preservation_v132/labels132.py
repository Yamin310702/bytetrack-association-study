import common132 as c
import numpy as np,pickle,json,collections
def main():
 p=c.verify();lock=json.loads((c.strict.OUT/'feature_lock.json').read_text());assert c.sha(c.strict.OUT/'feature_lock.json')==p['strict_feature_lock_sha256']
 for r in lock['files']:assert c.sha(r['path'])==r['sha256']
 owner=c.data.parent.data.module('anchorowner132',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;rows=[];summary=[]
 for inp in p['inputs']:
  seq=inp['scene'];gt=np.loadtxt(next(r['path'] for r in p['GT'] if r['scene']==seq),delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,inp['frames']+1)}
  with np.load(inp['cache']) as z:dd=z['boxes'].copy();off=z['offsets'].copy()
  memo={}
  def own(ref):
   f,k=ref
   if (f,k) not in memo:memo[f,k]=owner(dd[off[f-1]+k,:4],gg[f])
   return memo[f,k]
  groups=collections.defaultdict(list);counts=collections.Counter()
  for q in c.strict.probes(seq):
   target=[own(r) for r in q['new_refs']]
   if target[0] is None or target[0]!=target[1]:counts['unknown_target']+=1;continue
   target=target[0];yy=[];reason=[];uncertain=[]
   for refs,hi in zip(q['source_refs'],q['high_refs']):
    tail=[own(r) for r in refs];anchor=[own(r) for r in hi];known={x for x in tail+anchor if x is not None};un=sum(x is None for x in tail);uncertain.append(un)
    if len(known)>=2:y=0;rs='known_source_contradiction'
    elif len(anchor)==2 and anchor[0] is not None and anchor[0]==anchor[1]:y=int(anchor[0]==target);rs=('anchor_same_person_uncertain_tail' if un else 'anchor_same_person_clean') if y else 'anchor_different_person'
    else:y=-1;rs='unknown_anchor_identity'
    yy.append(y);reason.append(rs)
   y=np.array(yy,np.int64);pos=np.flatnonzero((y==1)&q['allowed'])
   if not len(pos):counts['no_anchor_positive']+=1;continue
   positive=min(pos,key=lambda j:(-uncertain[j],-q['pair'][j,25],q['candidates'][j]['old_ID']));neg=sorted(np.flatnonzero((y==0)&q['allowed']),key=lambda j:-float(q['pair'][j,2]))[:2];selected=np.full(len(y),-1,np.int64);selected[positive]=1;selected[neg]=0;source=q['source'][positive];hardpos=bool(uncertain[positive] or source[4]<.3 or source[16]>.3);hard=selected==0;hard[positive]=hardpos
   r=dict(q,labels=selected,reasons=reason,hard_negative=hard,supervised=False,positive=True,target_GT=target,candidate_IDs=[r['old_ID'] for r in q['candidates']],positive_source_index=int(positive),positive_unknown_tail_count=int(uncertain[positive]),hard_positive=hardpos);groups[q['gap_seconds']].append(r);counts['eligible_anchor_positives']+=1
  kept=[]
  for seconds,rr in groups.items():
   limit=p['collection']['positive_cap_per_scene_per_gap'];half=int(limit*.5);perperson=collections.Counter();chosen=[];seen=set()
   def choose(pool,cap):
    for r in sorted(pool,key=lambda r:r['priority']):
     if r['case'] in seen or perperson[r['target_GT']]>=p['collection']['positive_cap_per_GT_per_gap']:continue
     chosen.append(r);seen.add(r['case']);perperson[r['target_GT']]+=1
     if len(chosen)>=cap:return
   choose([r for r in rr if r['hard_positive']],half);choose(rr,limit);kept+=chosen
  rows+=kept;summary.append(dict(scene=seq,positive_probes=len(kept),hard_negative_pairs=sum(int((r['labels']==0).sum()) for r in kept),hard_positive_probes=sum(r['hard_positive'] for r in kept),uncertain_tail_positive_probes=sum(r['positive_unknown_tail_count']>0 for r in kept),unique_GT_people=len({r['target_GT'] for r in kept}),gap_1s=sum(r['gap_seconds']==1 for r in kept),gap_15s=sum(r['gap_seconds']==1.5 for r in kept),gap_2s=sum(r['gap_seconds']==2 for r in kept),eligible_anchor_positives=counts['eligible_anchor_positives']));print('ANCHOR LABEL',summary[-1],flush=True)
 with (c.OUT/'probe_examples.pkl').open('wb') as h:pickle.dump(rows,h,protocol=5)
 c.write(c.OUT/'probe_summary.csv',summary);c.save(c.OUT/'probe_data_lock.json',dict(path=str(c.OUT/'probe_examples.pkl'),sha256=c.sha(c.OUT/'probe_examples.pkl'),summary=summary,positive_probe_queries=len(rows),scene_GT_person_keys=len({(r['scene'],r['target_GT']) for r in rows}),augmentation_not_natural_episodes=True,unknown_crops_not_relabelled=True))
if __name__=='__main__':main()
