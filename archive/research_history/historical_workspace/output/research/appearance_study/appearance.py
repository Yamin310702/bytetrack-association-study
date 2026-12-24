"""HSV appearance ranking within unchanged full_priority3 eligibility gates."""
import importlib.util
from pathlib import Path
import sys
import types

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

PRIORITY = Path(__file__).resolve().parents[1]/"confirmed_priority_study"
spec = importlib.util.spec_from_file_location("appearance_priority_source", PRIORITY/"variant.py")
priority = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = priority
spec.loader.exec_module(priority)
DIM = 128


def descriptor(image, box):
    """Central 60% width and 15%-85% height, clipped to the actual image."""
    left, top, right, bottom = box
    w, h = right-left, bottom-top
    x1 = max(0, int(np.floor(left+.20*w)))
    x2 = min(image.shape[1], int(np.ceil(right-.20*w)))
    y1 = max(0, int(np.floor(top+.15*h)))
    y2 = min(image.shape[0], int(np.ceil(bottom-.15*h)))
    if x2-x1 < 4 or y2-y1 < 8:
        return np.zeros(DIM, dtype=np.float32)
    hsv = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0,1,2], None, [8,4,4], [0,180,0,256,0,256]).reshape(-1)
    hist /= float(hist.sum())
    return hist


def ranked_assign(tracks, detections, predictions, min_iou, min_scores, features, weight):
    if not tracks or not detections:
        return []
    a = np.stack([predictions[t.id] for t in tracks])
    b = np.stack([d.xyxy for d in detections])
    overlaps = priority.birth.original.iou_matrix(a,b)
    allowed = (overlaps>=min_iou) & (np.array([d.score for d in detections])[None]>=np.asarray(min_scores)[:,None])
    templates = np.stack([t.appearance for t in tracks])
    observations = np.stack([features[id(d)] for d in detections])
    valid = (templates.sum(axis=1)>0)[:,None] & (observations.sum(axis=1)>0)[None]
    roots_t, roots_d = np.empty_like(templates), np.empty_like(observations)
    np.sqrt(templates,out=roots_t); np.sqrt(observations,out=roots_d)
    similarity = np.clip(roots_t @ roots_d.T,0,1)
    quality = overlaps.copy()
    # Explicit outputs avoid the numerical environment's binary-add elision.
    mixed = np.empty_like(overlaps)
    np.multiply(overlaps,1-weight,out=mixed)
    np.add(mixed,weight*similarity,out=mixed)
    quality[valid] = mixed[valid]
    reward = np.zeros_like(overlaps)
    reward[allowed] = min(len(tracks),len(detections))+1+quality[allowed]
    rr,cc = linear_sum_assignment(reward,maximize=True)
    return [(int(r),int(c)) for r,c in zip(rr,cc,strict=True) if allowed[r,c]]


def create(weight, buffer):
    tracker = priority.create("full_priority3",buffer)
    namespace = tracker.update.__func__.__globals__
    original_priority_assign = namespace["assign"]
    closure = dict(zip(original_priority_assign.__code__.co_freevars, original_priority_assign.__closure__,strict=True))
    assert "plain_assign" in closure
    plain = closure["plain_assign"].cell_contents
    tracker.appearance_features = {}
    parent = namespace["Track"]

    class AppearanceTrack(parent):
        def __init__(self, tid, detection, frame):
            super().__init__(tid,detection,frame)
            self.appearance = tracker.appearance_features[id(detection)].copy()

        def update(self, detection, frame, *, high):
            super().update(detection,frame,high=high)
            hist = tracker.appearance_features[id(detection)]
            # Low-score measurements never overwrite an existing template.
            if high and hist.sum()>0:
                if self.appearance.sum()==0:
                    self.appearance=hist.copy()
                else:
                    self.appearance *= .90
                    self.appearance += .10*hist
                    self.appearance /= float(self.appearance.sum())

    def lowest_assign(tracks,detections,predictions,min_iou,min_scores):
        if weight==0:
            return plain(tracks,detections,predictions,min_iou,min_scores)
        return ranked_assign(tracks,detections,predictions,min_iou,min_scores,tracker.appearance_features,weight)

    def cell(value):
        return (lambda:value).__closure__[0]
    replacement = tuple(cell(lowest_assign) if name=="plain_assign" else old
                        for name,old in zip(original_priority_assign.__code__.co_freevars,original_priority_assign.__closure__,strict=True))
    namespace["assign"] = types.FunctionType(original_priority_assign.__code__,original_priority_assign.__globals__,
        original_priority_assign.__name__,original_priority_assign.__defaults__,replacement)
    namespace["Track"] = AppearanceTrack
    previous_update = tracker.update

    def update(self,detections,features):
        assert features.shape==(len(detections),DIM)
        self.appearance_features = {id(d):f for d,f in zip(detections,features,strict=True)}
        return previous_update(detections)
    tracker.update = types.MethodType(update,tracker)
    return tracker


def controls():
    red = np.zeros((100,80,3),dtype=np.uint8);red[:]=(0,0,255)
    blue = np.zeros_like(red);blue[:]=(255,0,0)
    box = np.array([0.,0.,80.,100.])
    r,b = descriptor(red,box),descriptor(blue,box)
    assert np.isclose(r.sum(),1) and np.isclose(np.sqrt(r)@np.sqrt(r),1)
    assert np.sqrt(r)@np.sqrt(b)<.01
    assert descriptor(red,np.array([1000.,0.,1100.,100.])).sum()==0
    class T:
        def __init__(self,tid,h):self.id,self.appearance=tid,h
    detections=[priority.birth.original.Detection(box.copy(),.9) for _ in range(2)]
    features={id(detections[0]):b,id(detections[1]):r}
    matches=ranked_assign([T(1,r),T(2,b)],detections,{1:box,2:box},.3,[.6,.6],features,.25)
    assert matches==[(0,1),(1,0)]
    # Color cannot override a failed spatial gate.
    assert not ranked_assign([T(1,r)],detections[:1],{1:box+500},.3,[.6],features,.25)
    for weight in (0,.25):
        t=create(weight,25)
        lengths=[]
        for _ in range(4):
            lengths.append(len(t.update([priority.birth.original.Detection(box.copy(),.2)],r[None])))
        assert lengths==[0,0,1,1]
        before=t.tracks[0].appearance.copy()
        t.update([priority.birth.original.Detection(box.copy(),.2)],b[None])
        assert np.array_equal(before,t.tracks[0].appearance)
    return True
