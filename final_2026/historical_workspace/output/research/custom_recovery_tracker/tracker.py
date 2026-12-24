"""AI-assisted custom OpenCV tracker; pretrained detection is a separate component.

Three controlled variants: original lifecycle, one-missed-frame IoU recovery,
and the same recovery with a prediction-covariance Mahalanobis gate.
This is a ByteTrack-style student implementation, not official ByteTrack.
"""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

VARIANTS=('baseline','recovery_iou','recovery_mahalanobis')
GATE=5.991464547107979  # Nominal chi-square(.95, 2); not calibrated coverage.

@dataclass(frozen=True)
class Detection:
    xyxy: np.ndarray
    score: float

@dataclass(frozen=True)
class Observation:
    track_id: int
    detection: Detection
    stage: str

def measurement(xyxy):
    left,top,right,bottom=xyxy
    return np.array([(left+right)/2,(top+bottom)/2,right-left,bottom-top])

class Track:
    def __init__(self,track_id,detection,frame):
        self.id=track_id;self.last_seen=frame;self.confirmed=False
        self.filter=cv2.KalmanFilter(8,4,0,cv2.CV_64F)
        self.filter.transitionMatrix=np.block([[np.eye(4),np.eye(4)],[np.zeros((4,4)),np.eye(4)]])
        self.filter.measurementMatrix=np.eye(4,8)
        observed=measurement(detection.xyxy)
        self.filter.statePost=np.r_[observed,np.zeros(4)].reshape(8,1)
        height=max(observed[3],1.)
        self.filter.errorCovPost=np.diag((height*np.array([.10]*4+[.0625]*4))**2)

    def predict(self):
        height=max(float(self.filter.statePost[3,0]),1.)
        self.filter.processNoiseCov=np.diag((height*np.array([.05]*4+[.00625]*4))**2)
        self.filter.measurementNoiseCov=np.eye(4)*(height*.05)**2
        cx,cy,w,h=self.filter.predict()[:4,0]
        w,h=max(w,1),max(h,1)
        return np.array([cx-w/2,cy-h/2,cx+w/2,cy+h/2])

    def update(self,detection,frame,*,high):
        self.filter.correct(measurement(detection.xyxy).reshape(4,1))
        self.last_seen=frame
        if high:self.confirmed=True

def iou_matrix(track_boxes,detection_boxes):
    a,b=track_boxes[:,None,:],detection_boxes[None,:,:]
    overlap=np.maximum(np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2]),0)
    intersection=overlap.prod(axis=-1)
    union=(a[...,2:]-a[...,:2]).prod(axis=-1)+(b[...,2:]-b[...,:2]).prod(axis=-1)-intersection
    return intersection/union

def squared_mahalanobis(track,detections):
    """Center residual and S = H_position P_pre H_position.T + R_position."""
    boxes=np.stack([d.xyxy for d in detections])
    centers=(boxes[:,:2]+boxes[:,2:])*.5
    residual=centers-track.filter.statePre[:2,0]
    h=track.filter.measurementMatrix[:2]
    projected=h@track.filter.errorCovPre@h.T
    s=np.empty((2,2));np.add(projected,track.filter.measurementNoiseCov[:2,:2],out=s)
    s=(s+s.T)*.5
    chol=np.linalg.cholesky(s)
    normalized=np.linalg.solve(chol,residual.T)
    return np.sum(normalized*normalized,axis=0)

def associate(tracks,detections,predictions,min_iou,min_scores,*,motion_gate=False,statistics=None):
    if not tracks or not detections:return []
    overlap=iou_matrix(np.stack([predictions[t.id] for t in tracks]),np.stack([d.xyxy for d in detections]))
    scores=np.array([d.score for d in detections])
    allowed=(overlap>=min_iou)&(scores>=np.asarray(min_scores)[:,None])
    if statistics is not None:statistics['iou_score_eligible_edges']=int(allowed.sum())
    if motion_gate:
        distance=np.stack([squared_mahalanobis(t,detections) for t in tracks])
        if statistics is not None:statistics['motion_rejected_edges']=int((allowed&(distance>GATE)).sum())
        allowed&=distance<=GATE
    # First maximize eligible pair count, then total IoU; same baseline rule.
    reward=np.where(allowed,min(len(tracks),len(detections))+1+overlap,0.)
    row,col=linear_sum_assignment(reward,maximize=True)
    return [(int(i),int(j)) for i,j in zip(row,col,strict=True) if allowed[i,j]]

class Tracker:
    def __init__(self,variant='baseline',buffer=30):
        if variant not in VARIANTS:raise ValueError(variant)
        if buffer<0:raise ValueError('buffer must be non-negative')
        self.variant=variant;self.buffer=buffer
        self.frame=0;self.next_id=1;self.tracks=[]
        self.recovery_events=[];self.recovery_statistics={}

    def update(self,detections):
        self.frame+=1
        self.recovery_events=[]
        self.recovery_statistics=dict(lost_candidates=0,iou_score_eligible_edges=0,motion_rejected_edges=0,recovered=0)
        for d in detections:
            if d.xyxy.shape!=(4,) or not np.isfinite(d.xyxy).all() or np.any(d.xyxy[2:]<=d.xyxy[:2]) or not 0<=d.score<=1:
                raise ValueError(f'Invalid detection at frame {self.frame}')
        self.tracks=[t for t in self.tracks if self.frame-t.last_seen-1<=(self.buffer if t.confirmed else 0)]
        predictions={t.id:t.predict() for t in self.tracks}
        high=[d for d in detections if d.score>=.60]
        low=[d for d in detections if .10<=d.score<.60]
        seen,used_high,used_low,outputs=set(),set(),set(),[]
        for row,col in associate(self.tracks,high,predictions,.30,[.60]*len(self.tracks)):
            track,detection=self.tracks[row],high[col]
            track.update(detection,self.frame,high=True)
            seen.add(track.id);used_high.add(col)
            outputs.append(Observation(track.id,detection,'high'))
        active=[t for t in self.tracks if t.confirmed and t.last_seen==self.frame-1 and t.id not in seen]
        for row,col in associate(active,low,predictions,.50,[.10]*len(active)):
            track,detection=active[row],low[col]
            track.update(detection,self.frame,high=False)
            seen.add(track.id);used_low.add(col)
            outputs.append(Observation(track.id,detection,'low'))
        if self.variant!='baseline':
            # Exactly one intervening missed frame; active tracks have priority.
            lost=[t for t in self.tracks if t.confirmed and t.id not in seen and self.frame-t.last_seen-1==1]
            remaining=[j for j in range(len(low)) if j not in used_low]
            candidates=[low[j] for j in remaining]
            stats=self.recovery_statistics;stats['lost_candidates']=len(lost)
            gated=self.variant=='recovery_mahalanobis'
            pairs=associate(lost,candidates,predictions,.50,[.10]*len(lost),motion_gate=gated,statistics=stats)
            for row,col in pairs:
                track,detection=lost[row],candidates[col]
                value=float(squared_mahalanobis(track,[detection])[0])
                overlap=float(iou_matrix(predictions[track.id][None],detection.xyxy[None])[0,0])
                self.recovery_events.append(dict(frame=self.frame,track_id=track.id,missed_frames=1,
                    score=detection.score,iou=overlap,mahalanobis_d2=value,gate=GATE,motion_gate_applied=gated))
                track.update(detection,self.frame,high=False)
                seen.add(track.id);used_low.add(remaining[col])
                outputs.append(Observation(track.id,detection,'recovery'))
            stats['recovered']=len(pairs)
        for col,detection in enumerate(high):
            if col not in used_high:
                self.tracks.append(Track(self.next_id,detection,self.frame));self.next_id+=1
        return sorted(outputs,key=lambda o:o.track_id)

def controls():
    box=np.array([100.,100.,140.,200.])
    for name in VARIANTS:
        tracker=Tracker(name)
        assert not tracker.update([Detection(box.copy(),.9)])
        assert tracker.update([Detection(box.copy(),.9)])[0].track_id==1
        assert not tracker.update([])
        out=tracker.update([Detection(box.copy(),.2)])
        assert bool(out)==(name!='baseline')
        if out:assert out[0].track_id==1 and out[0].stage=='recovery'
        tracker=Tracker(name)
        for _ in range(4):assert not tracker.update([Detection(box.copy(),.2)])
        tracker=Tracker(name)
        for dets in ([Detection(box.copy(),.9)],[Detection(box.copy(),.9)],[],[]):tracker.update(dets)
        assert not tracker.update([Detection(box.copy(),.2)])  # two missed frames
        assert tracker.update([Detection(box.copy(),.9)])[0].track_id==1
    # Gate changes only when uncertainty warrants it, with the same residual/IoU.
    wide=np.array([100.,100.,220.,200.]);t=Track(1,Detection(wide,.9),1);pred=t.predict()
    shifted=Detection(wide+np.array([20.,0.,20.,0.]),.2)
    t.filter.errorCovPre=np.eye(8);t.filter.measurementNoiseCov=np.eye(4)*25
    assert squared_mahalanobis(t,[shifted])[0]>GATE
    assert associate([t],[shifted],{1:pred},.50,[.10])==[(0,0)]
    assert not associate([t],[shifted],{1:pred},.50,[.10],motion_gate=True)
    t.filter.errorCovPre=np.eye(8)*100
    assert associate([t],[shifted],{1:pred},.50,[.10],motion_gate=True)==[(0,0)]
    return True
