from pathlib import Path
import sys,json,numpy as np
from bank114 import Bank
b=Bank(30,4,.3);d=np.array([[0,0,30,60,.9]],np.float32);v=np.zeros((1,512),np.float32);v[0,0]=1
for f in [1,2,4]:b.step([dict(track_id=1,det_index=0,stage='high')],d,v,f)
assert [x['frame'] for x in b.entries[1]]==[1,4]
for f,i in [(7,1),(10,2),(13,3)]:
 u=v.copy();u[:]=0;u[0,i]=1;b.step([dict(track_id=1,det_index=0,stage='high')],d,u,f)
assert len(b.entries[1])==4
bad=Bank(30,4,.3);dd=np.concatenate([d,d]);bad.step([dict(track_id=1,det_index=0,stage='high')],dd,np.concatenate([v,v]),1);assert not bad.entries
b2=Bank(30,4,.3)
for f in [1,4]:b2.step([dict(track_id=1,det_index=0,stage='high')],d,v,f)
from types import SimpleNamespace
q=dict(pair=np.zeros((1,26),np.float32),query=np.zeros(12,np.float32),new_ID=2,new_refs=[(4,0),(5,0)],allowed=np.array([True]),candidates=[dict(old_ID=1)])
s=SimpleNamespace(hist={2:[dict(vector=v[0])]});b2.prepare([q],d,v);out=b2.modify([q],s,5)[0];assert out['bank_refs'][1]==[(1,0),(4,0)] and out['pair'][0,0]>.99;assert all(f<5 for f,k in out['bank_refs'][1]);assert q['pair'][0,0]==0
r=dict(capacity_bound_verified=True,spacing_control_verified=True,overlapping_high_crop_rejected=True,query_uses_past_memory_only=True,original_features_not_mutated=True,no_GT_data=True)
p=Path(__file__).resolve().parent/'results/preflight.json';p.write_text(json.dumps(r,indent=2));print(r)
