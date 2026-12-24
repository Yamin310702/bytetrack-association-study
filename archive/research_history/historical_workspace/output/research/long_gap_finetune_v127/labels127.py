"""GT applied only after causal feature lock; conservative identity/prior labels."""
import common127 as c
import numpy as np,csv,pickle,collections,bisect
def main():
 p=c.verify();lock=__import__('json').loads((c.OUT/'collection_lock.json').read_text())
 for r in lock['files']:assert c.sha(r['path'])==r['sha256']
 owner=c.data.module('owner127',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;hist=collections.defaultdict(list)
 for r in csv.DictReader(open(c.OUT/'tracking/mining/CLEAR_matches.csv')):hist[r['sequence'],int(r['gt_id'])].append((int(r['frame']),int(r['track_id'])))
 for r in hist.values():r.sort()
 rows=[];summary=[]
 for inp in p['inputs']:
  seq=inp['scene'];fps=inp['fps'];gtpath=next(x['path'] for x in p['GT'] if x['scene']==seq);gt=np.loadtxt(gtpath,delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,inp['frames']+1)}
  with np.load(inp['cache']) as z:dd=z['boxes'].copy();off=z['offsets'].copy()
  memo={}
  def own(ref):
   f,k=ref
   if (f,k) not in memo:memo[f,k]=owner(dd[off[f-1]+k,:4],gg[f])
   return memo[f,k]
  for fr in c.records(seq):
   for view in ['stock','extended']:
    for q in fr[view]:
     newowners=[own(r) for r in q['new_refs']];target=newowners[0] if newowners[0] is not None and newowners[0]==newowners[1] else None;past=hist.get((seq,target),[]);idx=bisect.bisect_left(past,(q['birth'],-1));prior=past[idx-1][1] if idx else None;yy=[];reasons=[]
     for r in q['candidates']:
      hi=[own(ref) for ref in r['high_refs']];src=hi[0] if len(hi)>=2 and hi[0] is not None and hi[0]==hi[1] else None;conflict=src is not None and any(v is not None and v!=src for v in [own(ref) for ref in r['recent_refs']])
      if not r['allowed']:y=0;reason='structural_unsafe'
      elif target is None or src is None:y=-1;reason='unknown_identity'
      elif conflict:y=0;reason='source_identity_conflict'
      elif src!=target:y=0;reason='different_person'
      elif prior is None:y=-1;reason='no_verified_prior'
      elif r['old_ID']!=prior:y=0;reason='wrong_prior_ID'
      else:y=1;reason='verified_prior_relink'
      yy.append(y);reasons.append(reason)
     y=np.array(yy,np.int64);allowed=q['allowed'];positive=bool(((y==1)&allowed).any());complete=bool(np.all(y[allowed]>=0));gaps=np.array([r['gap_frames'] for r in q['candidates']]);hard=(y==0)&((q['pair'][:,2]>=.8)|(q['pair'][:,8]>=.3))
     rows.append(dict(scene=seq,view=view,frame=q['frame'],new_ID=q['new_ID'],case=f'{seq}:{q["frame"]}:{q["new_ID"]}',pair=q['pair'],query=q['query'],allowed=allowed,labels=y,reasons=reasons,hard_negative=hard,supervised=bool(allowed.any() and (positive or complete)),positive=positive,complete=complete,target_GT=target,prior_ID=prior,candidate_IDs=[r['old_ID'] for r in q['candidates']],gap_frames=gaps,long_mask=(gaps>int(fps))&allowed))
  for view in ['stock','extended']:
   rr=[r for r in rows if r['scene']==seq and r['view']==view];summary.append(dict(scene=seq,view=view,queries=len(rr),supervised=sum(r['supervised'] for r in rr),positive_queries=sum(r['positive'] for r in rr),positive_pairs=sum(int(((r['labels']==1)&r['allowed']).sum()) for r in rr),hard_negatives=sum(int((r['hard_negative']&r['allowed']).sum()) for r in rr),long_positive=sum(int(((r['labels']==1)&r['long_mask']).sum()) for r in rr),long_negative=sum(int(((r['labels']==0)&r['long_mask']).sum()) for r in rr),long_unknown=sum(int(((r['labels']<0)&r['long_mask']).sum()) for r in rr)))
  print('LABEL',summary[-1],flush=True)
 with (c.OUT/'examples.pkl').open('wb') as h:pickle.dump(rows,h,protocol=5)
 c.write(c.OUT/'data_summary.csv',summary);c.save(c.OUT/'data_lock.json',dict(path=str(c.OUT/'examples.pkl'),sha256=c.sha(c.OUT/'examples.pkl'),summary=summary,unique_queries=len({r['case'] for r in rows}),paired_views=len(rows),unknown_masked=True))
if __name__=='__main__':main()
