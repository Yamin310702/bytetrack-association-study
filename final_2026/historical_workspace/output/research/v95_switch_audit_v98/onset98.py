import common98 as c
import json,gzip,pickle,numpy as np
from assignment import iou_matrix
p=c.verify();seq='dancetrack0023';keep={102,107,108,109,119};frs={}
with gzip.open(c.OUT/'traces'/f'{seq}.pkl.gz','rb') as h:
 while True:
  try:r=pickle.load(h)
  except EOFError:break
  if r['frame'] in keep:frs[r['frame']]=r
root=c.parent.parent.verify()['data_root'];gt=np.loadtxt(c.parent.parent.a.Path(root)/'train'/seq/'gt/gt.txt',delimiter=',',ndmin=2);owner=c.module('v98_onset_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner
with np.load(c.parent.parent.OUT/'cache'/f'{seq}.npz') as z:off=z['offsets'];dd=z['boxes'];rows=[]
for f,fr in sorted(frs.items()):
 d=dd[off[f-1]:off[f]];g=gt[(gt[:,0]==f)&(gt[:,1]==3)][0,2:6].copy();g[2:]+=g[:2];best=float(iou_matrix([g],d[:,:4]).max()) if len(d) else 0.;ev=next((e for e in fr['events'] if e['track_id']==2),None);r=dict(frame=f,GT3_best_detection_IoU=best,source2_event=ev,source2_unique_owner=owner(d[ev['det_index'],:4],gt[gt[:,0]==f]) if ev else None,source2_edges=[])
 for st in fr['stages']:
  if 2 not in st['ids']:continue
  i=st['ids'].index(2)
  for ii,jj in st['pairs']:
   if ii==i:r['source2_edges'].append(dict(stage=st['stage'],det_index=st['indices'][jj],score=float(d[st['indices'][jj],4]),IoU=float(st['overlap'][i,jj]),reward=float(st['reward'][i,jj]) if st['reward'] is not None else None,appearance_cos=float(st['cos'][i,jj]) if st['cos'] is not None else None))
 rows.append(r)
c.save(c.OUT/'onset_example.json',rows);print(json.dumps(rows,indent=2))
