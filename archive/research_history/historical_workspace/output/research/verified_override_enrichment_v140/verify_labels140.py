"""Canonical-prior action labels, stronger than physical-identity-only probe labels."""
import common140 as c
import numpy as np,pickle,gzip,csv,json,collections,bisect
def main():
 p=c.verify();assert not (c.OUT/'verified_pool_lock.json').exists();lock=json.loads((c.OUT/'feature_lock.json').read_text())
 for f in lock['files']:assert c.sha(f['path'])==f['sha256']
 owner=c.data.parent.data.module('canonical_owner140',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;prior=collections.defaultdict(list);byold=collections.defaultdict(list)
 for r in csv.DictReader(open(c.data.parent.OUT/'tracking/mining/CLEAR_matches.csv')):
  seq=r['sequence'];f=int(r['frame']);g=int(r['gt_id']);old=int(r['track_id']);prior[seq,g].append((f,old));byold[seq,old].append((f,g))
 for rr in list(prior.values())+list(byold.values()):rr.sort()
 files=[];summaries=[]
 for inp in p['inputs']:
  seq=inp['scene'];gtpath=next(r['path'] for r in p['GT'] if r['scene']==seq);gt=np.loadtxt(gtpath,delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,inp['frames']+1)}
  with np.load(inp['cache']) as z:dd=z['boxes'].copy();off=z['offsets'].copy()
  memo={}
  def own(ref):
   f,k=ref
   if (f,k) not in memo:memo[f,k]=owner(dd[off[f-1]+k,:4],gg[f])
   return memo[f,k]
  counts=collections.Counter();seen=set();rows=[]
  for file in [r for r in lock['files'] if r['scene']==seq]:
   with gzip.open(file['path'],'rb') as h:
    while True:
     try:q=pickle.load(h)
     except EOFError:break
     if q['case'] in seen:continue
     seen.add(q['case']);targets=[own(ref) for ref in q['new_refs']]
     if len(targets)!=2 or targets[0] is None or targets[0]!=targets[1]:counts['unknown_target']+=1;continue
     target=targets[0];history=prior.get((seq,target),[]);ii=bisect.bisect_left(history,(q['birth'],-1));oldprior=history[ii-1][1] if ii else None;labels=[];reasons=[];handoffs=[]
     for cand,refs,highrefs in zip(q['candidates'],q['source_refs'],q['high_refs']):
      values=[own(ref) for ref in refs+highrefs];known={v for v in values if v is not None};old=cand['old_ID'];hh=byold.get((seq,old),[]);lo=bisect.bisect_right(hh,(q['source_frame'],10**12));up=bisect.bisect_left(hh,(q['birth'],-1));handoff=any(g!=target for f,g in hh[lo:up]);handoffs.append(handoff)
      if len(known)>=2:y=0;reason='known_mixed_source'
      elif len(values)>=2 and len(highrefs)>=2 and all(v is not None for v in values) and len(known)==1:
       source=next(iter(known))
       if source!=target:y=0;reason='verified_different_person'
       elif oldprior is None:y=-1;reason='no_verified_native_prior'
       elif old!=oldprior:y=0;reason='same_person_wrong_prior'
       elif handoff:y=0;reason='native_ID_handoff_during_gap'
       else:y=1;reason='verified_canonical_prior_dropout'
      else:y=-1;reason='unknown_source'
      labels.append(y);reasons.append(reason)
      if cand['allowed']:counts[reason]+=1
     q=dict(q,verified_labels=np.array(labels,np.int64),verified_reasons=reasons,target_GT=target,prior_raw_ID=oldprior,gap_handoff=handoffs,domain='canonical_dropout');rows.append(q);counts['known_target_queries']+=1
  path=c.OUT/'verified_pool'/f'{seq}.pkl.gz';path.parent.mkdir(exist_ok=True,parents=True)
  with gzip.open(path,'wb',compresslevel=2) as h:
   for q in rows:pickle.dump(q,h,protocol=5)
  files.append(dict(scene=seq,path=str(path),sha256=c.sha(path),queries=len(rows)));summaries.append(dict(scene=seq,**dict(counts)));print('VERIFY',seq,'target-known queries',len(rows),'canonical-safe edges',counts['verified_canonical_prior_dropout'],flush=True)
 c.save(c.OUT/'verified_pool_lock.json',dict(files=files,summary=summaries,raw_features_locked_before_GT=True,canonical_prior_verified=True,unknown_masked=True,simulation_only_not_natural_relinks=True))
if __name__=='__main__':main()
