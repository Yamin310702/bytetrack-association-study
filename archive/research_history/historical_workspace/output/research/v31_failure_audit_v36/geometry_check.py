from pathlib import Path
import json,hashlib,csv
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';SOURCE=HERE.parent/'independent_dancetrack_v35/results';METHODS=['IoU_KF']+[f'V31_rollout_data_s{s}' for s in [20261201,20261202,20261203]]
records=[]
for info in json.loads((SOURCE/'readiness.json').read_text())['sequences']:
 seq=info['sequence'];z=np.load(SOURCE/'cache'/f'{seq}.npz');outs={m:np.loadtxt(SOURCE/'trackers'/m/'data'/f'{seq}.txt',delimiter=',',ndmin=2) for m in METHODS}
 for a in outs.values():a[:,4:6]+=a[:,2:4]
 for f in range(1,info['frames']+1):
  lo,hi=z['offsets'][f-1:f+1];keys={tuple(row) for row in z['boxes'][lo:hi].astype(float).tolist()}
  for m,a in outs.items():
   for row in a[a[:,0]==f]:assert tuple(row[2:7].tolist()) in keys,(seq,m,f)
 records.append(dict(sequence=seq,all4outputs_raw_cached_boxes=True,output_rows=sum(len(a) for a in outs.values())))
 print('RAW GEOMETRY VERIFIED',seq,flush=True)
(OUT/'geometry_checks.json').write_text(json.dumps(dict(all76_exports_checked=True,all_outputs_equal_raw_cached_box_and_score=True,records=records),indent=2))
