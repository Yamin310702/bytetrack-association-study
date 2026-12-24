"""Own F1 stages plus soft identity re-scoring of already eligible lost rows."""
from dataclasses import dataclass,field
import numpy as np
from kalman import KalmanFilter
from assignment import iou_matrix,match_overlaps,hungarian
from matching_geometry import hold_observed_size
from size_tracker import Config

@dataclass
class Track:
    id:int
    box:object
    filter:object
    last_seen:int
    confirmed:bool
    state:str='tracked'
    history:list=field(default_factory=list)
    vector:object=None

class Tracker:
    def __init__(self,fps,gamma=0.,scorer=None):
        self.config=Config(max_missed=int(fps),low_recovery_gap=1,hold_lost_size=True)
        self.fps=fps;self.gamma=gamma;self.scorer=scorer;self.frame=0;self.next_id=1;self.tracks=[];self.events=[];self.id_audits=[]
    def update(self,detections,vectors,centres=None):
        d=np.asarray(detections,dtype=float).reshape(-1,5);vectors=np.asarray(vectors,np.float32).reshape(-1,64);assert len(d)==len(vectors)
        centres={} if centres is None else centres
        self.frame+=1;cfg=self.config
        self.tracks=[t for t in self.tracks if self.frame-t.last_seen-1<=(cfg.max_missed if t.confirmed else 0)]
        predictions={t.id:t.filter.predict() for t in self.tracks}
        for t in self.tracks:
            if t.confirmed and t.state=='lost':predictions[t.id]=hold_observed_size(predictions[t.id],t.box)
            if t.id in centres:
                b=predictions[t.id];delta=np.asarray(centres[t.id])-(b[:2]+b[2:])/2;predictions[t.id]=b+np.tile(delta,2)
        high=np.flatnonzero(d[:,4]>=cfg.high).tolist();low=np.flatnonzero((d[:,4]>=cfg.low)&(d[:,4]<cfg.high)).tolist()
        used_tracks=set();used_dets=set();outputs=[]
        def update_track(t,k,stage,overlap):
            elapsed=self.frame-t.last_seen;t.filter.update(d[k,:4]);t.history.append((self.frame,d[k,:4].copy(),float(d[k,4])))
            t.vector=vectors[k].copy();t.box=d[k,:4].copy();t.last_seen=self.frame;t.confirmed=True;t.state='tracked'
            used_tracks.add(t.id);used_dets.add(k);outputs.append([self.frame,t.id,*t.box,float(d[k,4])])
            self.events.append(dict(frame=self.frame,track_id=t.id,det_index=k,stage=stage,IoU=float(overlap),elapsed=elapsed))
        def stage(pool,indices,minimum,stage_name):
            if not pool or not indices:return
            overlap=iou_matrix([predictions[t.id] for t in pool],d[indices,:4])
            eligible=np.array([t.confirmed and len(t.history)>=2 and 2<=self.frame-t.last_seen<=8 for t in pool])
            if self.gamma==0 or not eligible.any():pairs=match_overlaps(overlap,minimum,cfg.assignment)
            else:
                logits=np.zeros_like(overlap);rows=np.flatnonzero(eligible)
                logits[rows]=self.scorer(np.stack([pool[i].vector for i in rows]),vectors[indices])
                if not np.any(logits):pairs=match_overlaps(overlap,minimum,cfg.assignment)
                else:
                    score=np.add(overlap,self.gamma*np.tanh(logits),out=np.empty_like(overlap))
                    allowed=(overlap>=minimum)&(score>=minimum)
                    nr,nc=score.shape;bonus=(min(nr,nc)+1)*(1+self.gamma)
                    costs=np.zeros((nr,nc+nr));costs[:,:nc]=np.where(allowed,-(bonus+score),0.)
                    pairs=[(i,j) for i,j in hungarian(costs) if j<nc and allowed[i,j]]
                self.id_audits.append(dict(frame=self.frame,stage=stage_name,lost_rows=int(eligible.sum()),candidate_pairs=int((overlap[eligible]>=minimum).sum())))
            if hasattr(self,'audit_hook'):self.audit_hook(self.frame,stage_name,pool,indices,minimum,overlap,pairs,predictions)
            for i,j in pairs:update_track(pool[i],indices[j],stage_name,overlap[i,j])
        stage([t for t in self.tracks if t.confirmed],high,cfg.high_iou,'high')
        stage([t for t in self.tracks if t.confirmed and t.id not in used_tracks and t.last_seen==self.frame-1],low,cfg.low_iou,'low')
        stage([t for t in self.tracks if t.confirmed and t.id not in used_tracks and 1<=self.frame-t.last_seen-1<=1],
            [k for k in low if k not in used_dets],cfg.low_iou,'recovery')
        stage([t for t in self.tracks if not t.confirmed],[k for k in high if k not in used_dets],cfg.high_iou,'confirmation')
        self.tracks=[t for t in self.tracks if t.confirmed]
        for t in self.tracks:
            if t.id not in used_tracks:t.state='lost'
        for k in high:
            if k in used_dets:continue
            b=d[k,:4].copy();t=Track(self.next_id,b,KalmanFilter(b),self.frame,self.frame==1,history=[(self.frame,b.copy(),float(d[k,4]))],vector=vectors[k].copy())
            self.next_id+=1;self.tracks.append(t);self.events.append(dict(frame=self.frame,track_id=t.id,det_index=k,stage='birth',IoU=''))
            if t.confirmed:outputs.append([self.frame,t.id,*b,float(d[k,4])])
        assert len({q[1] for q in outputs})==len(outputs)
        return outputs
