"""Observe recovery competition and optionally condition measurement noise on it."""
import importlib.util
from pathlib import Path
import sys

import numpy as np

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
import tracker as original

EVENTS=[]


def overlap(box,other):
    intersection=np.maximum(np.minimum(box[2:],other[2:])-np.maximum(box[:2],other[:2]),0).prod()
    union=np.prod(box[2:]-box[:2])+np.prod(other[2:]-other[:2])-intersection
    return float(intersection/union)


def create_tracker(policy,buffer):
    if policy not in ("base","score","context"):
        raise ValueError(policy)
    path=PROJECT/"tracker.py"
    name="recovery_context_"+policy
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    code=path.read_text()
    anchor="        predictions = {t.id: t.predict() for t in self.tracks}"
    assert code.count(anchor)==1
    code=code.replace(anchor,anchor+"""
        self.frame_predictions = predictions
        self.frame_context = {t.id: (t.confirmed, t.last_seen) for t in self.tracks}
""",1)
    exec(compile(code,str(path),"exec"),module.__dict__)
    owner=[]

    class ContextTrack(original.Track):
        def update(self,detection,frame,*,high):
            recovery=not high and self.confirmed and frame-self.last_seen==2
            covariance=self.filter.measurementNoiseCov.copy()
            factor=1.0
            if recovery:
                tracker=owner[0]
                own_iou=overlap(detection.xyxy,tracker.frame_predictions[self.id])
                rivals=[(tid,overlap(detection.xyxy,tracker.frame_predictions[tid]))
                        for tid,(confirmed,last_seen) in tracker.frame_context.items()
                        if tid!=self.id and confirmed and frame-last_seen<=2]
                rival_id,rival_iou=max(rivals,key=lambda item:item[1],default=(None,0.0))
                if policy=="score":
                    factor=.60/detection.score
                elif policy=="context":
                    factor=1.0 if rival_iou>=.30 else .60/detection.score
                EVENTS.append(dict(frame=frame,track_id=self.id,score=detection.score,
                                   frames_since_high=frame-self.last_high,own_iou=own_iou,
                                   max_other_track_iou=rival_iou,other_track_id=rival_id,
                                   iou_margin=own_iou-rival_iou,other_recent_tracks=len(rivals),
                                   covariance_multiplier=factor))
            self.filter.measurementNoiseCov=covariance*factor
            try:
                return super().update(detection,frame,high=high)
            finally:
                self.filter.measurementNoiseCov=covariance
    module.Track=ContextTrack
    tracker=module.Tracker("adaptive",buffer=buffer,low_recovery_gap=1)
    owner.append(tracker)
    return tracker
