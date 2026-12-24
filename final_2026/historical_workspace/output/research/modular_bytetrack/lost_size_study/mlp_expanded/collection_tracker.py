"""Own tracking modules. GT-free, detector-independent; no external tracking/filter/assignment API."""
from dataclasses import dataclass,field
import numpy as np
from kalman import KalmanFilter
from assignment import iou_matrix,match_overlaps
from ambiguity import recovery_mask
from matching_geometry import hold_observed_size
from learned_features import pair_features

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
    def __init__(self, config=Config(), pair_scorer=None, score_threshold=.5, fps=30):
        if not 0<=config.low<config.high<=1 or config.max_missed<0:
            raise ValueError('Invalid thresholds or retention')
        if type(config.low_recovery_gap) is not int or config.low_recovery_gap<0:
            raise ValueError('low_recovery_gap must be a nonnegative integer')
        self.pair_scorer=pair_scorer
        self.score_threshold=float(score_threshold);self.fps=float(fps)
        if not 0<=self.score_threshold<=1 or self.fps<=0:raise ValueError('Invalid scorer threshold/FPS')
        self.neural_candidates=[]
        self.config,self.frame,self.next_id = config,0,1
        self.tracks=[]
        self.events=[]
        self.recovery_candidates=[]
        self.geometry_audit=[]
        if config.recovery_margin is not None and not 0 < config.recovery_margin <= 1:
            raise ValueError("recovery_margin must be in (0,1]")

    def update(self, detections):
        # Each input row: x1,y1,x2,y2,score. Person class filtering happens in detector adapter.
        d = np.asarray(detections,dtype=float).reshape(-1,5)
        if not np.isfinite(d).all() or np.any(d[:,2:4]<=d[:,:2]) or np.any((d[:,4]<0)|(d[:,4]>1)):
            raise ValueError('Invalid detections')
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
            # Training collection only: observe active AND lost eligible pairs. Observer returns ones.
            pairs=[(int(i),int(j)) for i,j in zip(*np.nonzero(effective>=minimum))
                   if pool[i].confirmed and name in ('high','low','recovery')]
            if pairs and self.pair_scorer is not None:
                base,hist,lengths=pair_features(pool,indices,d,predictions,self.frame,self.fps,name,pairs,ov)
                metadata=[dict(frame=self.frame,stage=name,track_id=pool[i].id,det_index=indices[j],
                    last_seen=pool[i].last_seen,source_state=pool[i].state,IoU=float(ov[i,j]),
                    history_frames=[q[0] for q in pool[i].history]) for i,j in pairs]
                scores=np.asarray(self.pair_scorer(base,hist,lengths,metadata),dtype=float)
                if scores.shape!=(len(pairs),) or not np.isfinite(scores).all() or np.any((scores<0)|(scores>1)):
                    raise ValueError('Scorer must return one finite [0,1] score per candidate')
                for (i,j),score,meta in zip(pairs,scores,metadata,strict=True):
                    passed=bool(score>=self.score_threshold)
                    self.neural_candidates.append(dict(meta,score=float(score),passed=passed))
                    if not passed:effective[i,j]=-1.
            for i,j in match_overlaps(effective,minimum,cfg.assignment):
                t,k=pool[i],indices[j]
                missed_frames=self.frame-t.last_seen-1
                if cfg.motion:t.filter.update(d[k,:4])
                t.history.append((self.frame,d[k,:4].copy(),float(d[k,4])))
                t.history=t.history[-5:]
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
        assert len({q[1] for q in outputs})==len(outputs)
        return outputs

VARIANTS={
    'A_iou_greedy':dict(motion=False,assignment='greedy',two_stage=False),
    'B_kalman_greedy':dict(motion=True,assignment='greedy',two_stage=False),
    'C_kalman_hungarian':dict(motion=True,assignment='hungarian',two_stage=False),
    'D_two_stage':dict(motion=True,assignment='hungarian',two_stage=True),
}
