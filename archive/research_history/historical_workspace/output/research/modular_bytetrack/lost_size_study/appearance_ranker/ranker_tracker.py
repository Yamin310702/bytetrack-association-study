"""Own tracking modules. GT-free, detector-independent; no external tracking/filter/assignment API."""
from dataclasses import dataclass,field
import numpy as np
from kalman import KalmanFilter
from assignment import iou_matrix,match_overlaps,hungarian
from ambiguity import recovery_mask
from matching_geometry import hold_observed_size
from rank_features import features as rank_features,assign as rank_assign

@dataclass(frozen=True)
class Config:
    motion: bool = True
    assignment: str = 'hungarian'
    two_stage: bool = True
    high: float = .60
    low: float = .10
    high_iou: float = .30
    low_iou: float = .50
    max_missed: int = 30
    low_recovery_gap: int = 0
    recovery_margin: float | None = None
    hold_lost_size: bool = False

@dataclass
class Track:
    id: int
    box: np.ndarray
    filter: object
    last_seen: int
    confirmed: bool
    state: str = 'tracked'
    history: list = field(default_factory=list)

class Tracker:
    def __init__(self, config=Config(), weight=0., cosine_floor=None, broad_floor=None, margin=.05, broad_gap=None, ranker=None, bias=0., observer=None, fps=30, trace=False, collect_only=False):
        if not 0<=config.low<config.high<=1 or config.max_missed<0:
            raise ValueError('Invalid thresholds or retention')
        if type(config.low_recovery_gap) is not int or config.low_recovery_gap<0:
            raise ValueError('low_recovery_gap must be a nonnegative integer')
        self.weight=float(weight);self.cosine_floor=cosine_floor;self.broad_floor=broad_floor;self.margin=float(margin);self.broad_gap=broad_gap
        if not 0<=self.weight<=1:raise ValueError('Invalid appearance weight')
        self.gallery={};self.last_high={};self.appearance_events=[]
        self.ranker=ranker;self.bias=float(bias);self.observer=observer;self.fps=float(fps);self.trace=trace;self.collect_only=collect_only;self.ranker_events=[];self.neural_calls=0
        self.config,self.frame,self.next_id = config,0,1
        self.tracks=[]
        self.events=[]
        self.recovery_candidates=[]
        self.geometry_audit=[]
        if config.recovery_margin is not None and not 0 < config.recovery_margin <= 1:
            raise ValueError("recovery_margin must be in (0,1]")

    def update(self, detections, embeddings=None):
        # Each input row: x1,y1,x2,y2,score. Person class filtering happens in detector adapter.
        d = np.asarray(detections,dtype=float).reshape(-1,5)
        if not np.isfinite(d).all() or np.any(d[:,2:4]<=d[:,:2]) or np.any((d[:,4]<0)|(d[:,4]>1)):
            raise ValueError('Invalid detections')
        vectors=np.zeros((len(d),512),np.float32) if embeddings is None else np.asarray(embeddings,np.float32)
        if vectors.shape!=(len(d),512) or not np.isfinite(vectors).all():raise ValueError('Invalid embedding rows')
        norms=np.linalg.norm(vectors,axis=1);valid=norms>0
        if valid.any() and not np.allclose(norms[valid],1,atol=1e-4):raise ValueError('Expected normalized embeddings')
        self.frame+=1
        cfg=self.config
        self.tracks=[t for t in self.tracks if self.frame-t.last_seen-1 <= (cfg.max_missed if t.confirmed else 0)]
        predictions={t.id:(t.filter.predict() if cfg.motion else t.box.copy()) for t in self.tracks}
        # Association-only geometry. Kalman x/P/F/Q/R and measurement update are untouched.
        held_ids=set()
        if cfg.hold_lost_size:
            for t in self.tracks:
                if t.confirmed and t.state == 'lost':
                    predicted=predictions[t.id].copy()
                    predictions[t.id]=hold_observed_size(predicted,t.box)
                    held_ids.add(t.id)
                    self.geometry_audit.append(dict(frame=self.frame,track_id=t.id,
                        missed_frames=self.frame-t.last_seen-1,
                        predicted_width=float(predicted[2]-predicted[0]),
                        predicted_height=float(predicted[3]-predicted[1]),
                        matching_width=float(t.box[2]-t.box[0]),
                        matching_height=float(t.box[3]-t.box[1])))
        high=np.flatnonzero(d[:,4]>=cfg.high).tolist()
        low=np.flatnonzero((d[:,4]>=cfg.low)&(d[:,4]<cfg.high)).tolist()
        used_tracks,used_dets=set(),set()
        outputs=[]
        def stage(pool,indices,minimum,name):
            if not pool or not indices:return
            ov=iou_matrix([predictions[t.id] for t in pool],d[indices,:4])
            effective = ov.copy()
            if name == 'recovery':
                allowed, details = recovery_mask(ov, minimum, cfg.recovery_margin)
                for q in details:
                    self.recovery_candidates.append(dict(frame=self.frame,
                        track_id=pool[q['row']].id, det_index=indices[q['col']], **q))
                effective[~allowed] = -1.
            assign_min=minimum
            if (self.weight>0 or self.cosine_floor is not None) and name in ['high','recovery']:
                allowed=effective>=minimum;quality=ov.copy()
                for row,t in enumerate(pool):
                    if t.state!='lost' or t.id not in self.gallery:continue
                    template,when=self.gallery[t.id];assert when<self.frame
                    cosine=np.clip(vectors[indices]@template,-1,1);good=valid[indices]
                    quality[row,good]=(1-self.weight)*ov[row,good]+self.weight*(cosine[good]+1)/2
                    if self.cosine_floor is not None:allowed[row,good]&=cosine[good]>=self.cosine_floor
                effective=np.where(allowed,quality,-1.);assign_min=0.
            for i,j in match_overlaps(effective,assign_min,cfg.assignment):
                t,k=pool[i],indices[j]
                missed_frames=self.frame-t.last_seen-1
                if cfg.motion:t.filter.update(d[k,:4])
                t.history.append((self.frame,d[k,:4].copy(),float(d[k,4])));t.history=t.history[-5:]
                t.box=d[k,:4].copy();t.last_seen=self.frame;t.confirmed=True;t.state='tracked'
                used_tracks.add(t.id);used_dets.add(k)
                outputs.append([self.frame,t.id,*t.box,float(d[k,4])])
                self.events.append(dict(frame=self.frame,track_id=t.id,det_index=k,stage=name,IoU=float(ov[i,j]),missed_frames=missed_frames,matching_size_source='last_observation' if t.id in held_ids else 'kalman_prediction'))
        # 1. Confirmed active AND retained lost tracks have priority for high-score detections.
        stage([t for t in self.tracks if t.confirmed],high,cfg.high_iou,'high')
        # 2. Only previously active confirmed tracks get low-score matching (ByteTrack-style scope).
        if cfg.two_stage:
            stage([t for t in self.tracks if t.confirmed and t.id not in used_tracks and t.last_seen==self.frame-1],low,cfg.low_iou,'low')
        # Extra recovery: active tracks keep first use of low boxes.
        if cfg.two_stage and cfg.low_recovery_gap:
            lost = [t for t in self.tracks if t.confirmed and t.id not in used_tracks
                    and 1 <= self.frame-t.last_seen-1 <= cfg.low_recovery_gap]
            stage(lost,[k for k in low if k not in used_dets],cfg.low_iou,'recovery')
        # 3. Confirm tentative tracks using remaining high-score detections.
        stage([t for t in self.tracks if not t.confirmed],[k for k in high if k not in used_dets],cfg.high_iou,'confirmation')
        # Optional extra appearance recovery AFTER original active/low/tentative stages.
        # Only already-lost tracks and unused detections; no GT enters candidate generation.
        if self.broad_floor is not None:
            pool=[t for t in self.tracks if t.confirmed and t.state=='lost' and t.id not in used_tracks and t.id in self.gallery
                and (self.broad_gap is None or self.frame-t.last_seen-1<=self.broad_gap)]
            indices=[k for k in range(len(d)) if k not in used_dets and valid[k]]
            if pool and indices:
                templates=np.stack([self.gallery[t.id][0] for t in pool]);cosine=np.clip(templates@vectors[indices].T,-1,1);allowed=np.zeros_like(cosine,dtype=bool)
                for i,t in enumerate(pool):
                    assert self.gallery[t.id][1]<self.frame
                    ref=predictions[t.id];size=t.box[2:]-t.box[:2];centers=(d[indices,:2]+d[indices,2:4])/2;ratio=(d[indices,2:4]-d[indices,:2])/size
                    allowed[i]=(np.linalg.norm((centers-(ref[:2]+ref[2:])/2)/size,axis=1)<=2)&(ratio>=.25).all(1)&(ratio<=4).all(1)&(d[indices,4]>=cfg.low)
                pf,qf=rank_features(pool,indices,d,vectors,predictions,self.gallery,self.last_high,self.frame,self.fps,allowed,cosine)
                if self.observer is not None:self.observer(pool,indices,pf,qf,allowed.copy(),cosine.copy(),self.frame)
                if self.ranker is None:chosen=[] if self.collect_only else appearance_assignment(cosine,allowed,self.broad_floor,self.margin)
                else:
                    dp,dq=self.ranker(pf,qf);self.neural_calls+=int(allowed.any(1).sum());chosen=rank_assign(cosine,allowed,dp,dq,self.bias)
                    if self.trace:
                        selected=set(chosen)
                        for i,j in zip(*np.nonzero(allowed)):
                            self.ranker_events.append(dict(frame=self.frame,track_id=pool[i].id,det_index=indices[j],cosine=float(cosine[i,j]),pair_residual=float(dp[i,j]),no_match_residual=float(dq[i]),bias=self.bias,accepted=(i,j) in selected))
                for i,j in chosen:
                    t,k=pool[i],indices[j];gap=self.frame-t.last_seen-1;ov=float(iou_matrix([predictions[t.id]],[d[k,:4]])[0,0])
                    if cfg.motion:t.filter.update(d[k,:4])
                    t.history.append((self.frame,d[k,:4].copy(),float(d[k,4])));t.history=t.history[-5:]
                    t.box=d[k,:4].copy();t.last_seen=self.frame;t.confirmed=True;t.state='tracked';used_tracks.add(t.id);used_dets.add(k)
                    outputs.append([self.frame,t.id,*t.box,float(d[k,4])])
                    self.events.append(dict(frame=self.frame,track_id=t.id,det_index=k,stage='appearance_recovery',IoU=ov,missed_frames=gap,matching_size_source='last_observation'))
                    self.appearance_events.append(dict(frame=self.frame,track_id=t.id,det_index=k,cosine=float(cosine[i,j]),IoU=ov,gap=gap))
        self.tracks=[t for t in self.tracks if t.confirmed]
        for t in self.tracks:
            if t.id not in used_tracks:t.state='lost'
        for k in high:
            if k in used_dets:continue
            box=d[k,:4].copy()
            t=Track(self.next_id,box,KalmanFilter(box) if cfg.motion else None,self.frame,self.frame==1)
            t.history=[(self.frame,box.copy(),float(d[k,4]))]
            self.next_id+=1;self.tracks.append(t)
            self.events.append(dict(frame=self.frame,track_id=t.id,det_index=k,stage='birth',IoU=''))
            if t.confirmed:outputs.append([self.frame,t.id,*box,float(d[k,4])])
        # Only ordinary high/confirmation/birth observations update the causal gallery.
        for event in self.events:
            if event['frame']!=self.frame or event['stage'] not in ['birth','high','confirmation']:continue
            k=event['det_index'];tid=event['track_id']
            if not valid[k]:continue
            value=vectors[k].copy()
            if tid in self.gallery:
                value=.9*self.gallery[tid][0]+.1*value;value/=np.linalg.norm(value)
            self.gallery[tid]=(value,self.frame)
            self.last_high[tid]=(vectors[k].copy(),self.frame)
        assert len({q[1] for q in outputs})==len(outputs)
        return outputs

def appearance_assignment(cosine,broad_allowed,floor,margin):
    """Cost-limited one-to-one assignment with explicit unmatched dummy columns."""
    cosine=np.asarray(cosine,float);broad_allowed=np.asarray(broad_allowed,bool);nr,nc=cosine.shape
    if not nr or not nc:return []
    admitted=broad_allowed&(cosine>=floor)
    if margin>0:
        for i,j in zip(*np.nonzero(admitted.copy())):
            others_row=[cosine[i,k] for k in range(nc) if k!=j and broad_allowed[i,k]]
            others_col=[cosine[k,j] for k in range(nr) if k!=i and broad_allowed[k,j]]
            if (others_row and cosine[i,j]-max(others_row)<margin) or (others_col and cosine[i,j]-max(others_col)<margin):admitted[i,j]=False
    unmatched=-np.log(floor);cost=np.full((nr,nc+nr),unmatched);cost[:,:nc]=np.where(admitted,-np.log(np.maximum(cosine,1e-8)),100.)
    return [(i,j) for i,j in hungarian(cost) if j<nc and admitted[i,j] and cost[i,j]<unmatched]


VARIANTS={
    'A_iou_greedy':dict(motion=False,assignment='greedy',two_stage=False),
    'B_kalman_greedy':dict(motion=True,assignment='greedy',two_stage=False),
    'C_kalman_hungarian':dict(motion=True,assignment='hungarian',two_stage=False),
    'D_two_stage':dict(motion=True,assignment='hungarian',two_stage=True),
}
