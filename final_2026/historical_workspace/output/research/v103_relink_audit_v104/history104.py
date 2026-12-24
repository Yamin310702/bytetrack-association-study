import common104 as c
import json,numpy as np
p=c.verify();owner=c.module('hist_owner104',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;out=[]
for seq,tid,lo,hi in [('dancetrack0023',38,437,453),('dancetrack0027',21,265,271),('dancetrack0027',22,266,272)]:
 gt=np.loadtxt(c.Path(c.a.V96.verify()['data_root'])/'train'/seq/'gt/gt.txt',delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(lo,hi+1)}
 with np.load(c.a.cache('external',seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy()
 for fr,stage in c.a.frames('external',seq):
  f=fr['frame']
  if f<lo:continue
  if f>hi:break
  for e in fr['events']:
   if e['track_id']==tid:
    d=dd[off[f-1]+e['det_index']];out.append(dict(sequence=seq,raw_track=tid,frame=f,stage=e['stage'],det_index=e['det_index'],unique_owner=owner(d[:4],gg[f]),box=d[:4].tolist(),score=float(d[4])))
c.save(c.OUT/'raw_history_GT_evidence.json',out);print(json.dumps(out,indent=2))
