"""Single-frame post-clip NMS control from exact frozen pre-frame states.
Not a full-sequence trial: cached centres may only be reused at these unchanged pre-states.
"""
from pathlib import Path
import json,csv,copy,configparser,sys,collections
import replay as r
import numpy as np
from id_tracker import Track
from kalman import KalmanFilter
from assignment import iou_matrix
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';OLD=HERE.parent/'assignment_rivalry_v20/results';DATA=Path.home()/'Downloads/MOT17/train'
def owner(box,rows):
    if not len(rows):return None
    gb=rows[:,2:6].copy();gb[:,2:]+=gb[:,:2];ov=iou_matrix([box],gb)[0];valid=(rows[:,6]!=0)&(rows[:,7]==1)&(rows[:,4]>0)&(rows[:,5]>0);hits=np.flatnonzero((ov>=.5)&valid)
    return int(rows[hits[0],1]) if len(hits)==1 and not ((ov>=.5)&~valid).any() else None

def nms(boxes,threshold=.7):
    order=sorted(range(len(boxes)),key=lambda i:(-float(boxes[i,4]),i));keep=[]
    while order:
        k=order.pop(0);keep.append(k)
        if order:
            ov=iou_matrix(boxes[[k],:4],boxes[order,:4])[0];order=[j for j,v in zip(order,ov) if v<=threshold]
    # Preserve original ordering to avoid introducing an unrelated tie/order change.
    return sorted(keep)
def restore(snap,history,fps):
    t=r.Tracker(fps,0,None);t.frame=snap['frame']-1;t.next_id=max([int(tid) for tid,h in history.items() if h[0]['frame']<snap['frame']],default=0)+1;t.tracks=[]
    for m in snap['before_tracks']:
        b=np.array(m['source_box'],float);kf=KalmanFilter(b);kf.x=np.array(m['x'],float);kf.P=np.array(m['P'],float);hist=[(h['frame'],np.array(h['box']),h['score']) for h in history[str(m['track_id'])] if h['frame']<=m['last_seen']];t.tracks.append(Track(m['track_id'],b,kf,m['last_seen'],m['confirmed'],state=m['state'],history=hist,vector=np.zeros(64,np.float32)))
    return t

def main():
    # Simple semantic checks, including stable ties and disjoint boxes.
    assert nms(np.array([[0,0,10,10,.9],[0,0,10,10,.8],[20,0,30,10,.7]]))==[0,2]
    assert nms(np.array([[0,0,10,10,.9],[0,0,10,10,.9]]))==[0]
    births=list(csv.DictReader((OUT/'birth_origins.csv').open()));results=[]
    for row in births:
        scene=row['scene'];frame=int(row['birth_frame']);snap=next(x for x in json.loads((OUT/scene/'inspection.json').read_text()) if x['frame']==frame);history=json.loads((OLD/scene/'history.json').read_text());gt=np.loadtxt(DATA/scene/'gt/gt.txt',delimiter=',',ndmin=2);gt=gt[gt[:,0]==frame];config=configparser.ConfigParser();config.read(DATA/scene/'seqinfo.ini');fps=config.getint('Sequence','frameRate');boxes=np.asarray(snap['boxes'],float);cc={int(k):v for k,v in snap['centres'].items()};base=restore(snap,history,fps);baseout=base.update(boxes,np.zeros((len(boxes),64),np.float32),cc);aa=np.asarray(baseout,float).reshape(-1,7);bb=np.asarray(snap['outputs'],float).reshape(-1,7);assert aa.shape==bb.shape and aa.tobytes()==bb.tobytes();assert base.events==snap['events']
        keep=nms(boxes);modified=restore(snap,history,fps);output=modified.update(boxes[keep],np.zeros((len(keep),64),np.float32),cc)
        def stats(out):
            people=[owner(z[2:6],gt) for z in out];counts=collections.Counter(p for p in people if p is not None);return set(counts),sum(v-1 for v in counts.values()),sum(p is None for p in people)
        people0,duplicates0,unknown0=stats(baseout);people1,duplicates1,unknown1=stats(output);k=int(row['birth_det_index']);bbirth=[e['det_index'] for e in base.events if e['stage']=='birth'];mbirth=[keep[e['det_index']] for e in modified.events if e['stage']=='birth'];person=int(row['GT_person'])
        results.append(dict(scene=scene,frame=frame,target_new_track=int(row['newer_track']),source_boxes=len(boxes),postclip_NMS_boxes=len(keep),removed_boxes=len(boxes)-len(keep),target_detection_kept=k in keep,target_detection_still_birth=k in mbirth,baseline_births=len(bbirth),modified_births=len(mbirth),baseline_target_person_births=sum(owner(boxes[x,:4],gt)==person for x in bbirth),modified_target_person_births=sum(owner(boxes[x,:4],gt)==person for x in mbirth),baseline_unique_GT_people=len(people0),modified_unique_GT_people=len(people1),GT_people_lost=';'.join(map(str,sorted(people0-people1))),GT_people_gained=';'.join(map(str,sorted(people1-people0))),baseline_duplicate_GT_outputs=duplicates0,modified_duplicate_GT_outputs=duplicates1,baseline_unknown_outputs=unknown0,modified_unknown_outputs=unknown1))
    with (OUT/'single_frame_clip_control.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    summary=dict(inspected_birth_frames=len(results),exact_prefame_reconstruction_all=True,frames_any_box_removed=sum(r['removed_boxes']>0 for r in results),frames_target_detection_no_longer_birth=sum(not r['target_detection_still_birth'] for r in results),frames_person_coverage_lost=sum(bool(r['GT_people_lost']) for r in results),frames_person_coverage_gained=sum(bool(r['GT_people_gained']) for r in results),baseline_births=sum(r['baseline_births'] for r in results),modified_births=sum(r['modified_births'] for r in results),baseline_duplicate_outputs=sum(r['baseline_duplicate_GT_outputs'] for r in results),modified_duplicate_outputs=sum(r['modified_duplicate_GT_outputs'] for r in results),single_frame_only=True,not_tracking_metric_or_training=True,nms_semantic_tests=True)
    (OUT/'single_frame_clip_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
