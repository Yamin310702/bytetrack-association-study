"""Independently recheck the separate source-conflict supervision (not identity-pair labels)."""
import common134 as c
import numpy as np,pickle,collections
def main():
 p=c.verify();natural=pickle.load(open(c.data.OUT/'examples.pkl','rb'));idx={(r['scene'],r['view'],r['frame'],r['new_ID']):r for r in natural};aux=pickle.load(open(c.data.OUT/'source_aux.pkl','rb'));owner=c.data.parent.data.module('auxowner134',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;checks=[];counts=collections.Counter()
 for inp in p['inputs']:
  seq=inp['scene'];gt=np.loadtxt(next(r['path'] for r in p['GT'] if r['scene']==seq),delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,inp['frames']+1)}
  with np.load(inp['cache']) as z:dd=z['boxes'].copy();off=z['offsets'].copy()
  memo={}
  def own(ref):
   f,k=ref
   if (f,k) not in memo:memo[f,k]=owner(dd[off[f-1]+k,:4],gg[f])
   return memo[f,k]
  def conflict(refs):
   y=[own(ref) for ref in refs];known=[x for x in y if x is not None]
   return 1 if len(set(known))>=2 else 0 if len(y)>=2 and len(known)==len(y) and len(set(known))==1 else -1
  num=0;anum=0
  for fr in c.data.records(seq):
   for view in ['stock','extended']:
    for q in fr[view]:
     r=idx[seq,view,q['frame'],q['new_ID']]
     for j,refs in enumerate(q['source_refs']):assert conflict(refs)==int(r['source_conflict'][j]);num+=1
  for r in aux:
   if r['scene']!=seq:continue
   y=conflict(r['refs']);assert y==r['label'];counts[y]+=1;anum+=1
  checks.append(dict(scene=seq,natural_source_conflict_labels_checked=num,auxiliary_labels_checked=anum,mismatches=0))
 c.save(c.OUT/'source_conflict_audit.json',dict(checks=checks,natural_checked=sum(r['natural_source_conflict_labels_checked'] for r in checks),auxiliary_checked=sum(r['auxiliary_labels_checked'] for r in checks),auxiliary_clean=counts[0],auxiliary_conflict=counts[1],auxiliary_unknown=counts[-1],identity_pair_target_not_the_same_as_source_conflict_target=True,mismatches=0))
 print('Source labels checked:',sum(r['natural_source_conflict_labels_checked'] for r in checks),'aux:',dict(counts),'mismatches 0')
if __name__=='__main__':main()
