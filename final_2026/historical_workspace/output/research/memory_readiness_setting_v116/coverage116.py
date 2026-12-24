"""SameTRAIN13cases, allcandidateactivationcounts; no model scores or GT inference."""
import common116 as c
import numpy as np,pickle,json,collections
from features96 import Stream
from bank114 import Bank
from runtime115 import enrich
from read116 import ReadFlags
p=c.verify();assert not(c.OUT/'coverage_complete.json').exists();source=pickle.load((c.parent.OUT/'natural.pkl').open('rb'));idx={(r['scene'],r['frame'],r['new_ID']):r for r in source};cases=[];counts=collections.Counter();per=[]
for inp in c.parent.inputs():
 seq=inp['sequence'];spec=next(z for z in c.parent.verify()['inputs'] if z['scene']==seq)
 with np.load(spec['cache']) as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
 st=Stream(inp['info']['fps']);bank=Bank(inp['info']['fps'],capacity=8,overlap_limit=.3);read=ReadFlags();n=0
 for fr,hi in c.parent.frames(seq):
  f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];qs=st.queries(fr,hi,d,v);old=enrich(qs,st,bank,d,v,f);new=read.enrich(qs,st,bank,d,v,f)
  for q,o,a in zip(qs,old,new):
   r=idx[seq,f,q['new_ID']];om=o['mask'].any(1);nm=a['mask'].any(1);assert np.all(~om|nm);assert np.array_equal(o['memory'][o['mask']],a['memory'][o['mask']]);assert np.array_equal(o['current'],a['current']);newly=nm&~om;n+=1
   for j in np.flatnonzero(r['allowed']):
    kind='verified_positive' if r['labels'][j]==1 else 'known_negative' if r['labels'][j]==0 else 'unknown';counts['eligible_'+kind]+=1;counts['old_ready_'+kind]+=int(om[j]);counts['new_ready_'+kind]+=int(nm[j]);counts['newly_ready_'+kind]+=int(newly[j])
   js=np.flatnonzero((r['labels']==1)&r['allowed'])
   if len(js):j=int(js[0]);cases.append(dict(scene=seq,frame=f,new_ID=q['new_ID'],old_ID=r['candidate_IDs'][j],old_ready=bool(om[j]),new_ready=bool(nm[j]),source_bank_count=len(bank.entries.get(r['candidate_IDs'][j],[]))))
  st.step(fr['events'],d,v);bank.step(fr['events'],d,v,f);read.step(fr['events'],d,f)
 per.append(dict(scene=seq,queries=n,source_writer_unchanged=True));print('COVERAGE116',seq,n,flush=True)
assert len(cases)==35;old=sum(r['old_ready'] for r in cases);new=sum(r['new_ready'] for r in cases);assert old==22 and new==31 and sum(not r['old_ready'] and r['new_ready'] for r in cases)==9
c.save(c.OUT/'coverage_cases.json',cases);c.save(c.OUT/'coverage_counts.json',dict(counts));c.save(c.OUT/'coverage_complete.json',dict(old_positive_ready=old,new_positive_ready=new,recovered_memory_readiness=9,remaining_source_unready=4,source_write_unchanged=True,all_old_ready_inputs_exact=True,training_only=True,per_scene=per));print(json.dumps(dict(counts),indent=2))
