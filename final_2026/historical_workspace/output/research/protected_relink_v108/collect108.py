"""GT labels are added OFFLINE to streaming training-prefix features only."""
import common108 as c
import numpy as np,csv,pickle,json,collections,bisect
from features96 import Stream,PAIR_NAMES,QUERY_NAMES

def main():
 p=c.verify();owner=c.module('v95_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;matches=list(csv.DictReader(open(c.a.OUT/'tracking/mining/CLEAR_matches.csv')));hist=collections.defaultdict(list)
 for r in matches:
  if r['variant']=='V82' and int(r['frame'])<=p['train_end'][r['sequence']]:hist[r['sequence'],int(r['gt_id'])].append((int(r['frame']),int(r['track_id'])))
 for rr in hist.values():rr.sort()
 rows=[];counts=collections.Counter()
 for inp in c.a.inputs():
  seq=inp['sequence'];N=p['train_end'][seq];cache=np.load(c.cache('oof',seq));off=cache['offsets'].copy();dd=cache['boxes'].copy();vv=cache['reid'].copy();cache.close();gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gt=gt[gt[:,0]<=N];gg={f:gt[gt[:,0]==f] for f in range(1,N+1)};memo={};stream=Stream(inp['info']['fps'])
  def own(ref):
   f,k=ref
   if (f,k) not in memo:memo[f,k]=owner(dd[off[f-1]+k,:4],gg[f])
   return memo[f,k]
  for fr,stage in c.frames('oof',seq):
   f=fr['frame'];assert f<=N
   d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]]
   for q in stream.queries(fr,stage,d,v):
    newowners=[own(ref) for ref in q['new_refs']];target=newowners[0] if newowners[0] is not None and newowners[0]==newowners[1] else None;past=hist.get((seq,target),[]);i=bisect.bisect_left(past,(q['birth'],-1));prior=past[i-1][1] if i else None;labels=[];reasons=[]
    for r in q['candidates']:
     high=[own(ref) for ref in r['high_refs']];source=high[0] if len(high)>=2 and high[0] is not None and high[0]==high[1] else None;recent=[own(ref) for ref in r['recent_refs']];contradiction=source is not None and any(x is not None and x!=source for x in recent)
     if not r['allowed']:y=0;reason='structural_unsafe_action'
     elif target is None or source is None:y=-1;reason='unknown_identity'
     elif contradiction:y=0;reason='known_source_identity_conflict'
     elif source!=target:y=0;reason='different_person'
     elif prior is None:y=-1;reason='no_verified_prior_ID'
     elif r['old_ID']!=prior:y=0;reason='same_person_different_prior_ID'
     else:y=1;reason='verified_prior_relink'
     labels.append(y);reasons.append(reason);counts[reason]+=1
    y=np.array(labels,np.int64);valid=q['allowed'];complete=bool(np.all(y[valid]>=0));positive=bool(((y==1)&valid).any());supervised=bool(valid.any() and (complete or positive));x=q['pair'];hard=(y==0)&((x[:,2]>=.8)|(x[:,8]>=.3)) if len(x) else np.zeros(0,bool);rows.append(dict(scene=seq,frame=f,new_ID=q['new_ID'],case=f'{seq}:{f}:{q["new_ID"]}',pair=q['pair'],query=q['query'],allowed=q['allowed'],labels=y,reasons=reasons,hard_negative=hard,supervised=supervised,positive=positive,complete=complete,target_GT=target,prior_ID=prior,candidate_IDs=[r['old_ID'] for r in q['candidates']],new_refs=q['new_refs'],source_refs=[r['high_refs'] for r in q['candidates']]))
   stream.step(fr['events'],d,v)
  print('COLLECT',seq,N,'queries',sum(r['scene']==seq for r in rows),flush=True)
 c.OUT.mkdir(exist_ok=True)
 old=pickle.load((c.V95.OUT/'examples.pkl').open('rb'));idx={r['case']:r for r in rows}
 for r in old:
  new=idx[r['case']]
  for k in ['pair','query','allowed','labels','hard_negative']:assert np.array_equal(r[k],new[k]),(r['case'],k,'legacy example changed')
 assert len({r['case'] for r in rows})==len(rows)
 c.save(c.OUT/'legacy_example_checks.json',dict(all_original_queries_retained=len(old),all_features_labels_exact=True))
 with (c.OUT/'examples.pkl').open('wb') as f:pickle.dump(rows,f,pickle.HIGHEST_PROTOCOL)
 summaries=[]
 for seq in p['scenes']:
  r=[x for x in rows if x['scene']==seq];summaries.append(dict(scene=seq,queries=len(r),supervised_queries=sum(x['supervised'] for x in r),positive_queries=sum(x['positive'] for x in r),no_match_queries=sum(x['supervised'] and not x['positive'] for x in r),pairs=sum(len(x['labels']) for x in r),positive_pairs=sum(int((x['labels']==1).sum()) for x in r),known_negative_pairs=sum(int((x['labels']==0).sum()) for x in r),unknown_pairs=sum(int((x['labels']<0).sum()) for x in r),hard_negatives=sum(int(x['hard_negative'].sum()) for x in r)))
 c.save(c.OUT/'data_lock.json',dict(sha256=c.sha(c.OUT/'examples.pkl'),full_training_scenes_only=True,pair_names=PAIR_NAMES,query_names=QUERY_NAMES,reason_counts=dict(counts),per_scene=summaries));print(json.dumps(summaries,indent=2));c.verify()
if __name__=='__main__':main()
