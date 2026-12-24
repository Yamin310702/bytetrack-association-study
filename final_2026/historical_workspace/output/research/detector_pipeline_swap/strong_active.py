"""Custom high-stage priority and score-fusion ablations; no GT or recovery."""
import importlib.util
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment

PATH=Path(__file__).resolve().parents[1]/'custom_opencv_tracker/tracker.py'
spec=importlib.util.spec_from_file_location('priority_original_core',PATH)
base=importlib.util.module_from_spec(spec);sys.modules[spec.name]=base;spec.loader.exec_module(base)

def assign(tracks,detections,predictions,min_iou,min_scores,score_fusion=False):
    if not score_fusion:return base.assign(tracks,detections,predictions,min_iou,min_scores)
    if not tracks or not detections:return []
    overlap=base.iou_matrix(np.stack([predictions[t.id] for t in tracks]),np.stack([d.xyxy for d in detections]))
    score=np.array([d.score for d in detections])
    allowed=(overlap>=min_iou)&(score[None]>=np.asarray(min_scores)[:,None])
    reward=np.where(allowed,min(len(tracks),len(detections))+1+overlap*score[None],0.)
    row,col=linear_sum_assignment(reward,maximize=True)
    return [(int(i),int(j)) for i,j in zip(row,col,strict=True) if allowed[i,j]]

class Tracker:
    def __init__(self,buffer=30,priority=True,score_fusion=False,strong_priority=True):
        self.buffer=buffer;self.priority=priority;self.score_fusion=score_fusion
        self.strong_priority=strong_priority;self.strong_priority_matches=0
        self.frame=0;self.next_id=1;self.tracks=[]

    def update(self,detections):
        self.frame+=1
        for d in detections:
            if d.xyxy.shape!=(4,) or not np.isfinite(d.xyxy).all() or np.any(d.xyxy[2:]<=d.xyxy[:2]) or not 0<=d.score<=1:raise ValueError('Invalid detection')
        self.tracks=[t for t in self.tracks if self.frame-t.last_seen-1<=(self.buffer if t.confirmed else 0)]
        predictions={t.id:t.predict() for t in self.tracks}
        high=[d for d in detections if d.score>=.60];low=[d for d in detections if .10<=d.score<.60]
        seen,used_high,outputs=set(),set(),[]
        # Reserve only high boxes with a strong IoU match to an active track.
        # Remaining active tracks can still compete jointly with lost tracks.
        if self.priority and self.strong_priority:
            stable=[t for t in self.tracks if t.confirmed and t.last_seen==self.frame-1]
            pairs=assign(stable,high,predictions,.50,[.60]*len(stable),self.score_fusion)
            for row,col in pairs:
                t,d=stable[row],high[col];t.update(d,self.frame,high=True)
                seen.add(t.id);used_high.add(col);outputs.append(base.Observation(t.id,d,'high'))
                self.strong_priority_matches+=1
        groups=([t for t in self.tracks if t.confirmed and t.id not in seen],[t for t in self.tracks if not t.confirmed]) if self.priority else (self.tracks,)
        for tracks in groups:
            indices=[j for j in range(len(high)) if j not in used_high]
            candidates=[high[j] for j in indices]
            for row,col in assign(tracks,candidates,predictions,.30,[.60]*len(tracks),self.score_fusion):
                t,d=tracks[row],candidates[col];t.update(d,self.frame,high=True)
                seen.add(t.id);used_high.add(indices[col]);outputs.append(base.Observation(t.id,d,'high'))
        active=[t for t in self.tracks if t.confirmed and t.last_seen==self.frame-1 and t.id not in seen]
        for row,col in base.assign(active,low,predictions,.50,[.10]*len(active)):
            t,d=active[row],low[col];t.update(d,self.frame,high=False)
            outputs.append(base.Observation(t.id,d,'low'))
        for j,d in enumerate(high):
            if j not in used_high:self.tracks.append(base.Track(self.next_id,d,self.frame));self.next_id+=1
        return sorted(outputs,key=lambda o:o.track_id)

def controls():
    a=np.array([0.,0.,40.,100.]);b=a+np.array([25.,0.,25.,0.]);c=a+np.array([20.,0.,20.,0.])
    for priority,want in ((False,2),(True,1)):
        t=Tracker(priority=priority)
        for box in (a,a,b):t.update([base.Detection(box.copy(),.9)])
        assert t.update([base.Detection(c.copy(),.9)])[0].track_id==want
    # Direct score fusion changes preference between two eligible high boxes.
    t=base.Track(1,base.Detection(a,.9),1);p=t.predict()
    ds=[base.Detection(a.copy(),.60),base.Detection(a+np.array([2.,0.,2.,0.]),.99)]
    assert assign([t],ds,{1:p},.30,[.60])==[(0,0)]
    assert assign([t],ds,{1:p},.30,[.60],True)==[(0,1)]
    return True
