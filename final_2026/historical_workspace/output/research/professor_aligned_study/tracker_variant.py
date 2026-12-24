"""Core custom tracker with second-stage position-only motion-gate ablations."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

PROJECT=Path(__file__).resolve().parents[1]/"custom_opencv_tracker"
sys.path.insert(0,str(PROJECT))
import tracker as original

GATE=float(chi2.ppf(.95,2))
CONFIGS={
    "iou010":("fixed-010","none"),
    "iou015":("fixed-015","none"),
    "iou_adaptive":("adaptive","none"),
    "euclidean010":("fixed-010","euclidean"),
    "mahalanobis010":("fixed-010","mahalanobis"),
    "mahalanobis_adaptive":("adaptive","mahalanobis"),
}


def squared_distances(track,detections,measurement=None):
    """Centers only: R-normalized Euclidean versus innovation-covariance Mahalanobis."""
    if measurement is None:
        boxes=np.stack([d.xyxy for d in detections])
        measurement=(boxes[:,:2]+boxes[:,2:])*.5
    delta=measurement-track.filter.statePre[:2,0]
    h=track.filter.measurementMatrix[:2]
    r=track.filter.measurementNoiseCov[:2,:2].copy()
    covariance=np.empty((2,2),dtype=float)
    projected=h@track.filter.errorCovPre@h.T
    np.add(projected,r,out=covariance)
    covariance=(covariance+covariance.T)*.5
    a,b,c=float(covariance[0,0]),float(covariance[0,1]),float(covariance[1,1])
    determinant=a*c-b*b
    assert a>0 and c>0 and determinant>0
    dx,dy=delta[:,0],delta[:,1]
    sigma2=float(np.trace(r)/2)
    assert sigma2>0 and np.allclose(r,np.eye(2)*sigma2)
    euclidean=(dx*dx+dy*dy)/sigma2
    mahalanobis=(c*dx*dx-2*b*dx*dy+a*dy*dy)/determinant
    return euclidean,mahalanobis,covariance,np.linalg.norm(delta,axis=1)


def create(name,buffer):
    mode,gate=CONFIGS[name]
    path=PROJECT/"tracker.py"
    spec=importlib.util.spec_from_file_location("professor_tracker_"+name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    plain=module.assign
    owner=[]
    selected=[];rejected=[];counters=dict(low_calls=0,iou_score_eligible_edges=0,gate_rejected_edges=0,local_iou_selected_rejected=0)

    def assign(tracks,detections,predictions,min_iou,min_scores):
        if min_iou!=.50 or not tracks or not detections:
            return plain(tracks,detections,predictions,min_iou,min_scores)
        frame=owner[0].frame
        detection_boxes=np.stack([d.xyxy for d in detections])
        centers=(detection_boxes[:,:2]+detection_boxes[:,2:])*.5
        overlap=original.iou_matrix(np.stack([predictions[t.id] for t in tracks]),detection_boxes)
        allowed=(overlap>=min_iou)&(np.array([d.score for d in detections])[None]>=np.asarray(min_scores)[:,None])
        baseline=plain(tracks,detections,predictions,min_iou,min_scores)
        base_pairs=set(baseline)
        euclidean=np.empty_like(overlap);mahalanobis=np.empty_like(overlap)
        covariances=[];distances=np.empty_like(overlap)
        for i,t in enumerate(tracks):
            euclidean[i],mahalanobis[i],cov,distance=squared_distances(t,detections,centers)
            covariances.append(cov);distances[i]=distance
        gate_pass=np.ones_like(allowed) if gate=="none" else ((euclidean if gate=="euclidean" else mahalanobis)<=GATE)
        blocked=allowed&~gate_pass
        counters["low_calls"]+=1
        counters["iou_score_eligible_edges"]+=int(allowed.sum())
        counters["gate_rejected_edges"]+=int(blocked.sum())
        counters["local_iou_selected_rejected"]+=sum(blocked[r,c] for r,c in baseline)

        def record(i,j):
            t,d=tracks[i],detections[j]
            cov=covariances[i]
            return dict(frame=frame,track_id=t.id,score=d.score,iou=float(overlap[i,j]),
                euclidean_pixels=float(distances[i,j]),euclidean_d2=float(euclidean[i,j]),mahalanobis_d2=float(mahalanobis[i,j]),
                gate_threshold=GATE,euclidean_would_reject=bool(euclidean[i,j]>GATE),mahalanobis_would_reject=bool(mahalanobis[i,j]>GATE),
                covariance_xx=float(cov[0,0]),covariance_xy=float(cov[0,1]),covariance_yy=float(cov[1,1]),
                prediction_cx=float(t.filter.statePre[0,0]),prediction_cy=float(t.filter.statePre[1,0]),
                predicted_height=float(t.filter.statePre[3,0]),measurement_sigma=float(np.sqrt(t.filter.measurementNoiseCov[0,0])),
                frames_since_high=frame-t.last_high,score_floor=float(min_scores[i]),
                detection_x1=float(d.xyxy[0]),detection_y1=float(d.xyxy[1]),detection_x2=float(d.xyxy[2]),detection_y2=float(d.xyxy[3]))
        if gate=="none" and name=="iou010":
            selected.extend(record(i,j) for i,j in baseline)
        for i,j in zip(*np.nonzero(blocked)):
            rejected.append(dict(record(int(i),int(j)),was_local_iou_only_selected=(int(i),int(j)) in base_pairs))
        if gate=="none":return baseline
        eligibility=allowed&gate_pass
        reward=np.zeros_like(overlap)
        reward[eligibility]=min(len(tracks),len(detections))+1+overlap[eligibility]
        rr,cc=linear_sum_assignment(reward,maximize=True)
        return [(int(r),int(c)) for r,c in zip(rr,cc,strict=True) if eligibility[r,c]]

    module.assign=assign
    tracker=module.Tracker(mode,buffer=buffer,birth_threshold=.60,confirmation_floor=.60,low_recovery_gap=0)
    tracker.selected_low=selected;tracker.rejected_edges=rejected;tracker.gate_counters=counters
    owner.append(tracker)
    return tracker


def controls():
    # Same center residual passes when prediction uncertainty is larger.
    t=original.Track(1,original.Detection(np.array([0.,0.,40.,100.]),.9),1)
    t.predict()
    d=[original.Detection(np.array([15.,0.,55.,100.]),.2)]
    e,m,_,_=squared_distances(t,d)
    assert e[0]>GATE and m[0]<GATE
    t.filter.errorCovPre*=4
    e2,m2,s,_=squared_distances(t,d)
    assert np.array_equal(e,e2) and m2[0]<m[0]
    delta=original.measurement(d[0].xyxy)[:2]-t.filter.statePre[:2,0]
    assert np.isclose(m2[0],delta@np.linalg.solve(s,delta))
    # Hard gate removes a low match but never changes high-score association.
    for name in CONFIGS:
        tracker=create(name,30)
        b=np.array([100.,100.,140.,200.])
        assert not tracker.update([original.Detection(b.copy(),.9)])
        assert tracker.update([original.Detection(b.copy(),.9)])[0].track_id==1
        assert tracker.update([original.Detection(b.copy(),.2)])[0].track_id==1
    adaptive=create("iou_adaptive",30);fixed=create("iou010",30)
    b=np.array([100.,100.,140.,200.])
    for tracker in (adaptive,fixed):
        for score in (.9,.9,.2,.2):tracker.update([original.Detection(b.copy(),score)])
    assert not adaptive.update([original.Detection(b.copy(),.12)])
    assert fixed.update([original.Detection(b.copy(),.12)])
    return True
