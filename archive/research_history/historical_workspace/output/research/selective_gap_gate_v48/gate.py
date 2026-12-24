"""GT-free candidate expansion, fixed before evaluation. Never removes original edges."""
import numpy as np
from kalman import measurement
MAHA4_LIMIT=9.4877
COSINE_LIMIT=.80

def expand_gate(original,pool,indices,d,vectors,gallery,frame,mode):
    if mode not in ['motion','motion_appearance']:raise ValueError(mode)
    extra=np.zeros_like(original,dtype=bool)
    for i,t in enumerate(pool):
        if frame-t.last_seen-1<1:continue
        mean=t.filter.H@t.filter.x
        S=t.filter.H@t.filter.P@t.filter.H.T+t.filter.R
        residual=np.stack([measurement(d[k,:4])-mean for k in indices])
        dist=np.einsum('ij,ji->i',residual,np.linalg.solve(S,residual.T))
        permit=np.isfinite(dist)&(dist<=MAHA4_LIMIT)
        if mode=='motion_appearance':
            if t.id not in gallery:continue
            g=gallery[t.id][0];v=vectors[indices]
            permit &= (np.linalg.norm(g)>0)&(np.linalg.norm(v,axis=1)>0)&((v@g)>=COSINE_LIMIT)
        extra[i]=permit
    added=extra&~original
    return original|extra,dict(added_edges=int(added.sum()),rows_with_added_edges=int(added.any(axis=1).sum()),original_edges=int(original.sum()))
