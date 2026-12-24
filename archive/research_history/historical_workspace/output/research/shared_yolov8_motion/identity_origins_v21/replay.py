"""Unchanged cached replay; full causal states only at offline-selected inspection frames."""
from pathlib import Path
import sys,types,json,csv,copy,hashlib,configparser
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';OLD=HERE.parent/'assignment_rivalry_v20/results';ROOT=HERE.parent.parent
for p in [ROOT/'modular_bytetrack',ROOT/'modular_bytetrack/ambiguity_recovery',ROOT/'modular_bytetrack/lost_size_study',HERE.parent/'identity_joint_v10']:sys.path.insert(0,str(p))
import numpy as np
from id_tracker import Tracker
from matching_geometry import hold_observed_size
CODE=next(c for c in Tracker.update.__code__.co_consts if isinstance(c,types.CodeType) and c.co_name=='stage')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def serial(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,dict):return {k:serial(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [serial(x) for x in v]
    return v
def update(t,boxes,centres):
    stages=[];active={}
    def trace(frame,event,arg):
        if frame.f_code is not CODE:return
        l=frame.f_locals
        if event=='call':
            ids=[x.id for x in l['pool']];s=dict(stage=l['stage_name'],minimum=l['minimum'],track_ids=ids,indices=list(l['indices']),predictions=[l['predictions'][tid].copy() for tid in ids]);stages.append(s);active[id(frame)]=s
        elif event=='return':
            s=active.pop(id(frame));s.update(pairs=[list(p) for p in l.get('pairs',[])],overlap=l.get('overlap',np.empty((len(s['track_ids']),len(s['indices'])))).copy())
    old=sys.getprofile();sys.setprofile(trace)
    try:out=t.update(boxes,np.zeros((len(boxes),64),np.float32),centres)
    finally:sys.setprofile(old)
    return out,stages

def main():
    plan=json.loads((OUT/'plan.json').read_text());summaries=[]
    for scene in plan['scenes']:
        root=OUT/scene;root.mkdir(parents=True,exist_ok=True);marker=root/'complete.json'
        if marker.exists():summaries.append(json.loads(marker.read_text()));continue
        for name,h in plan['sources'][scene].items():
            if name!='gt_sha256':assert digest(OLD/scene/name)==h
        conf=configparser.ConfigParser();conf.read(Path.home()/'Downloads/MOT17/train'/scene/'seqinfo.ini');fps=conf.getint('Sequence','frameRate');cache=np.load(OLD/scene/'detections.npz');offsets=cache['offsets'];boxesall=cache['boxes'];centres=json.loads((OLD/scene/'centres.json').read_text());t=Tracker(fps,0,None);records=[];exports=[];events=[]
        for frame in range(1,len(offsets)):
            b=boxesall[offsets[frame-1]:offsets[frame]];cc={int(k):v for k,v in centres[frame-1].items()};before_count=len(t.events)
            if frame in plan['critical_frames'][scene]:
                before=[]
                for track in t.tracks:
                    predicted=copy.deepcopy(track.filter).predict()
                    if track.confirmed and track.state=='lost':predicted=hold_observed_size(predicted,track.box)
                    before.append(dict(track_id=track.id,confirmed=track.confirmed,state=track.state,last_seen=track.last_seen,source_box=track.box.copy(),x=track.filter.x.copy(),P=track.filter.P.copy(),KF_only_prediction=predicted))
                out,stages=update(t,b,cc);records.append(dict(frame=frame,boxes=b.copy(),centres=cc,before_tracks=before,stages=stages,events=copy.deepcopy(t.events[before_count:]),outputs=copy.deepcopy(out)))
            else:out=t.update(b,np.zeros((len(b),64),np.float32),cc)
            exports.extend(out);events.extend(t.events[before_count:])
            if frame%150==0:print(scene,frame,'cached replay',flush=True)
        aa=np.asarray(exports,float).reshape(-1,7);bb=np.loadtxt(OLD/scene/'outputs.csv',delimiter=',',ndmin=2);assert aa.shape==bb.shape and aa.tobytes()==bb.tobytes()
        (root/'inspection.json').write_text(json.dumps(serial(records)));(root/'events.json').write_text(json.dumps(serial(events)));summary=dict(scene=scene,frames=len(offsets)-1,inspection_frames=len(records),cached_replay_byte_exact_V20=True,inspection_sha256=digest(root/'inspection.json'),events_sha256=digest(root/'events.json'));marker.write_text(json.dumps(summary,indent=2));summaries.append(summary);print('COMPLETE',summary,flush=True)
    (OUT/'replay_checks.json').write_text(json.dumps(dict(scenes=summaries,all_outputs_byte_exact=True,no_detector_or_model_update=True,no_GT_inputs_to_tracker=True),indent=2))
if __name__=='__main__':main()
