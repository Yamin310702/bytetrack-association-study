import ce_config as q
import types,sys
import numpy as np,torch
from assignment import hungarian

def inputs(tracker,pool,indices,d,overlap,stage,predictions,vectors):
    collected=[];stagev={'high':0,'low':1,'recovery':2,'confirmation':3}[stage]/3
    for i,t in enumerate(pool):
        elapsed=tracker.frame-t.last_seen
        if not(t.confirmed and len(t.history)>=2 and 1<=elapsed<=8):continue
        jj=np.flatnonzero(overlap[i]>= (tracker.config.high_iou if stage in ['high','confirmation'] else tracker.config.low_iou))
        if not len(jj):continue
        kk=np.asarray(indices)[jj];a=t.vector[None,:];b=vectors[kk];wh=np.maximum(t.box[2:]-t.box[:2],1.);center=(predictions[t.id][:2]+predictions[t.id][2:])/2
        delta=((d[kk,:2]+d[kk,2:4])/2-center)/wh;ratio=np.log(np.maximum(d[kk,2:4]-d[kk,:2],1.)/wh)
        geometry=np.column_stack((overlap[i,jj],d[kk,4],delta,ratio,np.full(len(jj),elapsed/8),np.full(len(jj),stagev)))
        pair=np.concatenate((np.abs(a-b),a*b,geometry),axis=1).astype(np.float32)
        ov=np.sort(overlap[i,jj]);query=np.array([ov[-1],ov[-2] if len(ov)>1 else 0,d[kk,4].max(),np.log1p(len(jj)),elapsed/8,t.history[-1][2],np.log1p(len(t.history)),stagev],np.float32)
        old=tracker.scorer(a,b)[0] if 2<=elapsed<=8 else np.zeros(len(jj));base=(4*overlap[i,jj]+tracker.gamma*np.tanh(old)).astype(np.float32)
        assert pair.shape==(len(jj),136)
        collected.append(dict(row=i,columns=jj,pair=pair,query=query,base=base,history=t.history[-2:],boxes=d[kk,:4].copy(),track_id=t.id,stage=stage,frame=tracker.frame))
    return collected

def choose(tracker,pool,indices,d,overlap,minimum,stage,predictions,vectors):
    groups=inputs(tracker,pool,indices,d,overlap,stage,predictions,vectors)
    if getattr(tracker,'observer',None):
        for g in groups:tracker.observer(g)
    model=getattr(tracker,'neural',None)
    if model is None:return None
    nr,nc=overlap.shape;allowed=overlap>=minimum;score=overlap.copy()
    oldrows=[i for i,t in enumerate(pool) if t.confirmed and len(t.history)>=2 and 2<=tracker.frame-t.last_seen<=8]
    if oldrows:
        score[oldrows]=np.add(score[oldrows],tracker.gamma*np.tanh(tracker.scorer(np.stack([pool[i].vector for i in oldrows]),vectors[indices])),out=np.empty_like(score[oldrows]));allowed&=score>=minimum
    bonus=(min(nr,nc)+1)*(1+tracker.gamma);costs=np.zeros((nr,nc+nr));costs[:,:nc]=np.where(allowed,-(bonus+score),1e6)
    for g in groups:
        with torch.no_grad():logits=model(torch.from_numpy(g['pair']),torch.from_numpy(g['query']),torch.from_numpy(g['base'])).numpy()
        i=g['row'];jj=g['columns'];costs[i,:nc]=1e6;valid=allowed[i,jj];costs[i,jj[valid]]=logits[-1]-logits[:-1][valid]
        tracker.nn_audits.append(dict(frame=tracker.frame,stage=stage,track_id=g['track_id'],candidates=len(jj),no_match_wins=bool(logits[-1]>=logits[:-1].max())))
    return [(i,j) for i,j in hungarian(costs) if j<nc and costs[i,j]<0 and allowed[i,j]]

def tracker_class():
    code=q.SOURCE.read_text();anchor='            eligible=np.array('
    pos=code.index(anchor);inject="            neural_pairs=choose(self,pool,indices,d,overlap,minimum,stage_name,predictions,vectors)\n            if neural_pairs is not None:\n                for i,j in neural_pairs:update_track(pool[i],indices[j],stage_name,overlap[i,j])\n                return\n"
    code=code[:pos]+inject+code[pos:];m=types.ModuleType('ce_own_tracker');m.__file__=str(q.SOURCE);sys.modules[m.__name__]=m;m.__dict__['choose']=choose;exec(compile(code,str(q.SOURCE),'exec'),m.__dict__)
    return m.Tracker
