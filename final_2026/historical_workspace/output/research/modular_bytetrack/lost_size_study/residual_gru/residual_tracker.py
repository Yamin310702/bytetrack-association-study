"""Own tracking modules. GT-free, detector-independent; no external tracking/filter/assignment API."""
from dataclasses import dataclass,field
import numpy as np
from kalman import KalmanFilter
from assignment import iou_matrix,match_overlaps
from ambiguity import recovery_mask
from matching_geometry import hold_observed_size
from residual_features import features,apply_correction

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
    def __init__(self, config=Config(), predictor=None, gain=1., observer=None, fps=30):
        if not 0<=config.low<config.high<=1 or config.max_missed<0:
            raise ValueError('Invalid thresholds or retention')
        if type(config.low_recovery_gap) is not int or config.low_recovery_gap<0:
            raise ValueError('low_recovery_gap must be a nonnegative integer')
        self.predictor=predictor;self.gain=float(gain);self.observer=observer;self.fps=float(fps)
        if not 0<=self.gain<=1 or self.fps<=0:raise ValueError('Invalid gain/FPS')
        self.corrections=[]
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
        if self.observer is not None:
            pool=[t for t in self.tracks if t.confirmed]
            if pool:
                base,hist,lengths,refs=features(pool,self.frame,self.fps)
                self.observer(base,hist,lengths,refs,[dict(frame=self.frame,track_id=t.id,last_seen=t.last_seen,
                    state=t.state,history_frames=[f for f,b,s in t.history]) for t in pool])
        if self.predictor is not None and self.gain != 0:
            pool=[t for t in self.tracks if t.confirmed and t.state=='lost']
            if pool:
                base,hist,lengths,refs=features(pool,self.frame,self.fps)
                delta=np.asarray(self.predictor(base,hist,lengths),dtype=float)
                if delta.shape!=(len(pool),4) or not np.isfinite(delta).all():raise ValueError('Invalid residuals')
                for t,residual in zip(pool,delta,strict=True):
                    predictions[t.id]=apply_correction(predictions[t.id],t.box,residual,self.gain)
                    self.corrections.append(dict(frame=self.frame,track_id=t.id,gain=self.gain,
                        dx=float(residual[0]),dy=float(residual[1]),dlogw=float(residual[2]),dlogh=float(residual[3])))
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
            for i,j in match_overlaps(effective,minimum,cfg.assignment):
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
