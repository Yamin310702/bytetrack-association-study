"""Check collection vs online feature construction, with no models or GT labels."""
import common115 as c
import numpy as np,pickle
from features96 import Stream
from bank114 import Bank
from runtime115 import enrich
p=c.verify();rows=pickle.load((c.OUT/'natural.pkl').open('rb'));idx={(r['scene'],r['frame'],r['new_ID']):r for r in rows};vectors,starts,_=c.library();checks=[]
for seq in p['selection_scenes']:
 fps,N,off,dets,vs,frames=c.reference.scene('train',seq);stream=Stream(fps);bank=Bank(fps,capacity=8,overlap_limit=.3);n=0
 for fr,hi in frames:
  f=fr['frame'];d=dets[off[f-1]:off[f]];v=vs[off[f-1]:off[f]];qs=stream.queries(fr,hi,d,v);ctx=enrich(qs,stream,bank,d,v,f)
  for q,x in zip(qs,ctx):
   r=idx[seq,f,q['new_ID']];mask=r['memory']>=0;assert np.array_equal(x['mask'],mask);assert np.array_equal(x['memory'][mask],vectors[r['memory'][mask]]);assert np.array_equal(x['current'],vectors[r['current']]);assert np.array_equal(x['meta'][mask],r['meta'][mask]);assert np.array_equal(q['pair'],r['pair']) and np.array_equal(q['query'],r['query']);n+=1
  stream.step(fr['events'],d,v);bank.step(fr['events'],d,v,f)
 checks.append(dict(scene=seq,frames=N,natural_queries=n,all_memory_current_metadata_pair_query_exact=True))
c.save(c.OUT/'online_input_consistency.json',checks);print(checks)
