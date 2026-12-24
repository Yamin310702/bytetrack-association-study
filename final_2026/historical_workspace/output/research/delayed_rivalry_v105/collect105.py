"""Offline GT labels for natural pending snapshots and real column rivals."""
import common105 as c
import json,csv,pickle,collections,bisect,numpy as np
from features96 import Stream
from pending105 import Pending,register,PAIR_NAMES,QUERY_NAMES

def main():
 p=c.verify();assert not (c.OUT/'examples.pkl').exists();owner=c.module('pending_owner105',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;hist=collections.defaultdict(list)
 for r in csv.DictReader((c.a.a.OUT/'tracking/mining/CLEAR_matches.csv').open()):
  if r['variant']=='V82':hist[r['sequence'],int(r['gt_id'])].append((int(r['frame']),int(r['track_id'])))
 for rr in hist.values():rr.sort()
 rows=[];ranks=[];counts=collections.Counter();stats=[]
 for inp in c.a.a.inputs():
  seq=inp['sequence'];N=p['train_end'][seq];gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,N+1)};stream=Stream(inp['info']['fps']);pending=Pending(inp['info']['fps']);memo={}
  with np.load(c.a.cache('oof',seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
  def own(ref):
   f,k=ref
   if (f,k) not in memo:memo[f,k]=owner(dd[off[f-1]+k,:4],gg[f])
   return memo[f,k]
  for fr,high in c.a.frames('oof',seq):
   f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];pending.add(register(stream.queries(fr,high,d,v),stream));qs=pending.build(fr,high,d,v,stream);labeled=[]
   for q in qs:
    ow=[own(ref) for ref in q['new_refs']];target=ow[0] if len(ow)==2 and ow[0] is not None and ow[0]==ow[1] else None;allowners=[own(ref) for ref in q['all_new_refs']];conflict=target is not None and any(g is not None and g!=target for g in allowners);target=None if conflict else target;past=hist[seq,target] if target is not None else [];ix=bisect.bisect_left(past,(q['birth'],-1));prior=past[ix-1][1] if ix else None;labels=[];reasons=[]
    for r in q['candidates']:
     oo=[own(ref) for ref in r['high_refs']];source=oo[0] if len(oo)==2 and oo[0] is not None and oo[0]==oo[1] else None;rec=[own(ref) for ref in r['recent_refs']];contra=source is not None and any(g is not None and g!=source for g in rec)
     if not r['allowed']:y=0;reason='structural_unsafe_action'
     elif target is None or source is None:y=-1;reason='unknown_identity'
     elif contra:y=0;reason='known_source_conflict'
     elif target!=source:y=0;reason='different_person'
     elif prior is None:y=-1;reason='no_verified_prior_ID'
     elif r['old_ID']!=prior:y=0;reason='same_person_wrong_prior_ID'
     else:y=1;reason='correct_prior_relink'
     labels.append(y);reasons.append(reason);counts[reason]+=1
    y=np.array(labels,np.int64);valid=q['allowed'];positive=bool(((y==1)&valid).any());complete=bool(np.all(y[valid]>=0));hard=(y==0)&((q['pair'][:,2]>=.8)|(q['pair'][:,8]>=.3)) if len(y) else np.zeros(0,bool);r=dict(scene=seq,frame=f,new_ID=q['new_ID'],birth=q['birth'],confirmation=q['confirmation'],age=q['age'],case=f'{seq}:{q["confirmation"]}:{q["new_ID"]}',pair=q['pair'],query=q['query'],allowed=valid,labels=y,reasons=reasons,hard_negative=hard,supervised=bool(valid.any() and (complete or positive)),positive=positive,target_GT=target,prior_ID=prior,candidate_IDs=[z['old_ID'] for z in q['candidates']],new_refs=q['new_refs'],all_new_refs=q['all_new_refs'],source_refs=[z['high_refs'] for z in q['candidates']],cohort_IDs=q['cohort_IDs']);rows.append(r);labeled.append(r)
   cols=collections.defaultdict(list)
   for r in labeled:
    for j,(old,y,al) in enumerate(zip(r['candidate_IDs'],r['labels'],r['allowed'])):
     if al and y>=0:cols[old].append((r,j,int(y)))
   for old,cc in cols.items():
    pos=[(r,j) for r,j,y in cc if y==1];neg=[(r,j) for r,j,y in cc if y==0]
    for a,i in pos:
     for b,j in neg:ranks.append(dict(scene=seq,frame=f,old_ID=old,pos_new=a['new_ID'],neg_new=b['new_ID'],posp=a['pair'][i],posq=a['query'],negp=b['pair'][j],negq=b['query']))
   pending.finish(f,[]);stream.step(fr['events'],d,v)
  rr=[r for r in rows if r['scene']==seq];stats.append(dict(scene=seq,unique_frames=N,pending_events=len({r['case'] for r in rr}),snapshots=len(rr),positive_snapshots=sum(r['positive'] for r in rr),unique_positive_events=len({r['case'] for r in rr if r['positive']}),positive_people=len({r['target_GT'] for r in rr if r['positive']}),known_negative_pairs=sum(int((r['labels']==0).sum()) for r in rr),unknown_pairs=sum(int((r['labels']<0).sum()) for r in rr),column_rank_tuples=sum(r['scene']==seq for r in ranks)));print(stats[-1],flush=True)
 path=c.OUT/'examples.pkl';pickle.dump(dict(rows=rows,ranks=ranks),path.open('wb'),protocol=5);c.save(c.OUT/'data_lock.json',dict(sha256=c.sha(path),per_scene=stats,reason_counts=dict(counts),pair_names=PAIR_NAMES,query_names=QUERY_NAMES,unknowns_not_negative=True,only_training_scenes=True));c.verify()
if __name__=='__main__':main()
