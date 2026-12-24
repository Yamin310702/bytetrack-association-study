import sys,json,gzip,pickle,numpy as np
from pathlib import Path
h=Path(__file__).resolve().parent;sys.path.insert(0,str(h));import common91 as c
from assignment import iou_matrix
p=c.verify();inp=next(x for x in c.inputs() if x['sequence']=='MOT17-04-FRCNN');gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);spec=next(x for x in p['cache'] if x['scene']==inp['sequence'])
with np.load(spec['path']) as z:off=z['offsets'][:526].copy();d=z['boxes'][:off[-1]].copy()
seen={}
with gzip.open(c.OUT/'traces/MOT17-04-FRCNN.pkl.gz','rb') as f:
 while True:
  try:r=pickle.load(f)
  except EOFError:break
  if r['method']=='bound_only_s20261201' and r['frame'] in [428,429] and r['kind']=='stage' and r['stage']=='recovery' and 80 in r['ids']:
   ff=r['frame'];i=r['ids'].index(80);gg=gt[(gt[:,0]==ff)&(gt[:,1]==87)&(gt[:,6]!=0)&(gt[:,7]==1)][0];bb=gg[2:6].copy();bb[2:]+=bb[:2];ds=d[off[ff-1]:off[ff]];good=set(np.flatnonzero(iou_matrix([bb],ds[:,:4])[0]>=.5).tolist());seen[ff]=[dict(det=k,allowed=bool(r['allowed'][i,j]),prediction_IoU=float(r['overlap'][i,j]),prior=float(r['before'][i,j]),final=float(r['after'][i,j])) for j,k in enumerate(r['indices']) if k in good]
print(json.dumps(seen,indent=2));c.save(c.OUT/'GT87_intermediate_gate_checks.json',seen)

assert len(seen)==2 and all(not x["allowed"] for rows in seen.values() for x in rows)
