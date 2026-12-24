"""Human-readable training-only examples and secondary semantic labels; no training edits."""
import common103 as c
import numpy as np,json,pickle,csv,collections
p=c.verify();rows=pickle.load((c.OUT/'examples.pkl').open('rb'));legacy={r['case'] for r in pickle.load((c.V95.OUT/'examples.pkl').open('rb'))};owner=c.module('semantic103',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;out=[];co=collections.Counter()
for inp in c.a.inputs():
 seq=inp['sequence'];N=p['train_end'][seq];gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,N+1)}
 with np.load(c.cache('oof',seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy()
 memo={}
 def own(ref):
  f,k=ref
  if (f,k) not in memo:memo[f,k]=owner(dd[off[f-1]+k,:4],gg[f])
  return memo[f,k]
 for r in [r for r in rows if r['scene']==seq]:
  for j,tid in enumerate(r['candidate_IDs']):
   hh=[own(ref) for ref in r['source_refs'][j]];g=hh[0] if len(hh)==2 and hh[0] is not None and hh[0]==hh[1] else None;secondary=g is not None and r['target_GT'] is not None and g==r['target_GT'] and r['prior_ID'] is not None and tid!=r['prior_ID'];new=r['case'] not in legacy
   if secondary:co['secondary_sameperson_wrongprior']+=1;co['secondary_eligible']+=int(r['allowed'][j]);co['secondary_structurally_forbidden']+=int(not r['allowed'][j]);co['secondary_new_after_prefix']+=int(new)
   out.append(dict(scene=seq,frame=r['frame'],new_ID=r['new_ID'],candidate_ID=tid,target_GT=r['target_GT'],source_high_memory_GT=g,correct_prior_ID_before_birth=r['prior_ID'],allowed=bool(r['allowed'][j]),label=int(r['labels'][j]),reason=r['reasons'][j],secondary_sameperson_wrongprior=secondary,hard_negative=bool(r['hard_negative'][j]),new_after_original_prefix=new,source_high_frames='|'.join(str(z[0]) for z in r['source_refs'][j]),new_observation_frames='|'.join(str(z[0]) for z in r['new_refs'])))
c.write(c.OUT/'training_pairs.csv',out);pos=[r for r in rows if r['positive']];co['verified_positive_people']=len({(r['scene'],r['target_GT']) for r in pos});co['verified_positive_queries']=len(pos);co['new_queries']=sum(r['case'] not in legacy for r in rows);co['new_positive_queries']=sum(r['case'] not in legacy for r in pos);c.save(c.OUT/'semantic_summary.json',dict(counts=dict(co),note='Secondary semantic categories overlap structural negatives;not additional pairs and not extra eligible wrongpriorcases. No training labels changed.'));print(json.dumps(dict(co),indent=2))
