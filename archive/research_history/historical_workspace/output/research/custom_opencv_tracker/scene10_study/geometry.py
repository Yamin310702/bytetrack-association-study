"""Compare the Kalman path of T55 with and without the frame-231 update."""
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
sys.path.insert(0,str(PROJECT))
from tracker import Detection,Tracker,measurement
import all_scenes as study

ROOT=PROJECT/"all_scenes_results"
SCENE="MOT17-10-FRCNN"
with np.load(ROOT/"cache"/f"{SCENE}.npz") as saved:
    boxes,offsets=saved["boxes"],saved["offsets"]
gt=np.loadtxt(ROOT/"gt"/SCENE/"gt/gt.txt",delimiter=",")
observations=[]
for variant,skip in (("recover_gap1",False),("skip_recovery_231",True)):
    tracker=Tracker("adaptive",buffer=30,low_recovery_gap=1)
    rows=[]
    for f,(start,end) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
        tracker.low_recovery_gap=0 if skip and f==231 else 1
        result=tracker.update([Detection(d[:4],float(d[4])) for d in boxes[start:end]])
        if f not in (229,231,232,245,253):continue
        track=next(t for t in tracker.tracks if t.id==55)
        g=gt[(gt[:,0]==f)&(gt[:,1]==18)][0]
        ref=np.r_[g[2:4],g[2:4]+g[4:6]]
        def corner(state):
            cx,cy,w,h=state[:4]
            return np.array([cx-w/2,cy-h/2,cx+w/2,cy+h/2])
        pred=corner(track.filter.statePre[:,0])
        overlap=np.maximum(np.minimum(pred[2:],ref[2:])-np.maximum(pred[:2],ref[:2]),0).prod()
        union=np.prod(pred[2:]-pred[:2])+g[4:6].prod()-overlap
        candidate=next((o for o in result if o.track_id==55),None)
        rows.append(dict(variant=variant,frame=f,last_seen=track.last_seen,
                         prior_state=track.filter.statePre[:,0].tolist(),
                         posterior_state=track.filter.statePost[:,0].tolist(),
                         predicted_box=pred.tolist(),gt_box=ref.tolist(),predicted_gt_iou=float(overlap/union),
                         emitted=bool(candidate),measurement=measurement(candidate.detection.xyxy).tolist() if candidate else None,
                         score=candidate.detection.score if candidate else None))
        if f==253:
            target=np.loadtxt(HERE/"trackers/skip_recovery_231/data"/f"{SCENE}.txt",delimiter=",")
            target=target[(target[:,0]==253)&(target[:,1]==55)][0]
            target_box=np.r_[target[2:4],target[2:4]+target[4:6]]
            overlap=np.maximum(np.minimum(pred[2:],target_box[2:])-np.maximum(pred[:2],target_box[:2]),0).prod()
            union=np.prod(pred[2:]-pred[:2])+target[4:6].prod()-overlap
            rows[-1]["iou_with_G18_detection"]=float(overlap/union)
    observations.extend(rows)
(HERE/"kalman_geometry.json").write_text(json.dumps(observations,indent=2)+"\n")
for r in observations:
 print(r["variant"],r["frame"],"prior_xy",r["prior_state"][:2],"velocity",r["posterior_state"][4:6],
       "detection_iou",r.get("iou_with_G18_detection"),"emitted",r["emitted"])
