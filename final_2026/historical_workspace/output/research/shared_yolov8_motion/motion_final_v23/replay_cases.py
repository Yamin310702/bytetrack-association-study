from pathlib import Path
import sys,json,csv,copy,types,time
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';OLD=HERE.parent/'postclip_sequence_v22/results'
sys.path.insert(0,str(HERE.parent/'association_training_v18'));import assoc_config as q
import infer_res as io
import contexts,runtime
from id_tracker import Tracker
from matching_geometry import hold_observed_size
import numpy as np,torch
CODE=next(c for c in Tracker.update.__code__.co_consts if isinstance(c,types.CodeType) and c.co_name=='stage')
def serial(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,dict):return {k:serial(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [serial(x) for x in v]
    return v

def traced(t,b,centres):
    stages=[];active={}
    def observe(f,event,arg):
        if f.f_code is not CODE:return
        l=f.f_locals
        if event=='call':
            ids=[x.id for x in l['pool']];item=dict(stage=l['stage_name'],minimum=l['minimum'],track_ids=ids,det_indices=list(l['indices']),predictions=[l['predictions'][tid].copy() for tid in ids]);stages.append(item);active[id(f)]=item
        elif event=='return':active.pop(id(f)).update(pairs=[list(p) for p in l.get('pairs',[])],overlap=l.get('overlap',np.empty((len(l['pool']),len(l['indices'])))).copy())
    old=sys.getprofile();sys.setprofile(observe)
    try:out=t.update(b,np.zeros((len(b),64),np.float32),centres)
    finally:sys.setprofile(old)
    return out,stages

def mot(rows):return [[f,tid,x,y,x2-x,y2-y,s,-1,-1,-1] for f,tid,x,y,x2,y2,s in rows]
def exact(a,b):assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
def target_meta(t,tid):
    found=next((x for x in t.tracks if x.id==tid),None)
    if found is None:return dict(track_present=False)
    pred=copy.deepcopy(found.filter).predict()
    if found.confirmed and found.state=='lost':pred=hold_observed_size(pred,found.box)
    return dict(track_present=True,track_id=tid,last_seen=found.last_seen,confirmed=found.confirmed,state=found.state,box=found.box.copy(),KF_prediction=pred,x=found.filter.x.copy(),P=found.filter.P.copy(),last_two_observations=copy.deepcopy(found.history[-2:]))

def main():
    plan=json.loads((OUT/'plan.json').read_text());seed=plan['seed'];checkpoint=Path(plan['checkpoint']['path']);assert q.digest(checkpoint)==plan['checkpoint']['sha256'];torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);io.cv2.setNumThreads(1);model,_=q.source.load(checkpoint);model.eval().requires_grad_(False);checks=[]
    for phase in ['validation','evaluation']:
        cases=[c for c in plan['cases'] if c['phase']==phase];root=OUT/'tracking'/phase;methods=[f's{seed}_r640_a000',f's{seed}_r640_a025']+[f's{seed}_r640_drop_{c["case"]}' for c in cases]
        if (root/'replay_checks.json').exists():continue
        for scene,info in q.source.reference.split(phase).items():
            relevant=[c for c in cases if c['scene']==scene];base=OLD/'arms/original/tracking'/phase;off=Tracker(info['fps'],0,None);on=Tracker(info['fps'],0,None);hist={'OFF':{},'ON':{}};exports={'OFF':[],'ON':[]};branches={};maps={};evidence={};cache=np.load(base/'detections'/f's{seed}_r640'/f'{scene}.npz')
            for frame in range(1,info['validation_frames']+1):
                atframe=[c for c in relevant if c['frame']==frame]
                for case in atframe:
                    branches[case['case']]=dict(t=copy.deepcopy(on),h=copy.deepcopy(hist['ON']),rows=copy.deepcopy(exports['ON']),case=case)
                    evidence[case['case']]=dict(case=case,meta_before=target_meta(on,case['intervention_track_id']))
                original=info['first_original_frame']+frame-1;image,tr=io.letterbox(q.source.reference.DATA/scene/'img1'/f'{original:06d}.jpg',640)
                with torch.no_grad():
                    raw=model.detector(image);p3=model.features[0].detach().clone();pred=raw[0] if isinstance(raw,(tuple,list)) else raw;boxes=io.decode(pred,tr,.1);exact(boxes,cache['boxes'][cache['offsets'][frame-1]:cache['offsets'][frame]])
                    for mode,t,alpha in [('OFF',off,0.),('ON',on,.25)]:
                        centres,details=runtime.correction_centers(model,t,hist[mode],maps,p3,io.virtual320(tr,640),info['fps'],alpha)
                        if atframe:out,stages=traced(t,boxes,centres)
                        else:out=t.update(boxes,np.zeros((len(boxes),64),np.float32),centres);stages=[]
                        contexts.observe(t,boxes,hist[mode]);exports[mode].extend(out)
                        for case in atframe:evidence[case['case']][mode]=dict(details=details,stages=stages,outputs=out)
                    for label,b in branches.items():
                        t=b['t'];centres,details=runtime.correction_centers(model,t,b['h'],maps,p3,io.virtual320(tr,640),info['fps'],.25);target=b['case']['intervention_track_id'];intervene=frame==b['case']['frame'];removed=centres.pop(target,None) if intervene else None
                        if intervene:
                            out,stages=traced(t,boxes,centres);evidence[label]['DROP']=dict(correction_was_present=removed is not None,removed_centre=removed,details_before_removal=details,stages=stages,outputs=out);evidence[label]['detections']=boxes
                        else:out=t.update(boxes,np.zeros((len(boxes),64),np.float32),centres)
                        contexts.observe(t,boxes,b['h']);b['rows'].extend(out)
                    maps[frame]=p3;maps={f:v for f,v in maps.items() if frame-f<8}
                if frame%150==0:print(phase,scene,frame,'case replay',flush=True)
            for mode,suffix in [('OFF','a000'),('ON','a025')]:
                ref=base/'MOT17/trackers'/f's{seed}_r640_{suffix}'/'data'/f'{scene}.txt';exact(np.asarray(mot(exports[mode]),float),np.loadtxt(ref,delimiter=',',ndmin=2));file=root/'MOT17/trackers'/f's{seed}_r640_{suffix}'/'data'/f'{scene}.txt';file.parent.mkdir(parents=True,exist_ok=True)
                if not file.exists():file.symlink_to(ref)
                q.save(file.with_suffix('.json'),dict(prediction_sha256=q.digest(file),checkpoint_sha256=plan['checkpoint']['sha256'],fresh_full_replay_exact=True))
            for case in cases:
                label=case['case'];file=root/'MOT17/trackers'/f's{seed}_r640_drop_{label}'/'data'/f'{scene}.txt';file.parent.mkdir(parents=True,exist_ok=True)
                if label in branches:
                    with file.open('w',newline='') as f:csv.writer(f).writerows(mot(branches[label]['rows']))
                else:
                    ref=base/'MOT17/trackers'/f's{seed}_r640_a025'/'data'/f'{scene}.txt'
                    if not file.exists():file.symlink_to(ref)
                q.save(file.with_suffix('.json'),dict(prediction_sha256=q.digest(file),checkpoint_sha256=plan['checkpoint']['sha256'],single_track_single_frame_drop=case,unchanged_other_scene=label not in branches))
            for label,ev in evidence.items():q.save(OUT/'cases'/label/'runtime.json',serial(ev))
            checks.append(dict(phase=phase,scene=scene,OFF_full_replay_exact=True,ON_full_replay_exact=True,raw_detections_exact=True));print('SCENE COMPLETE',phase,scene,flush=True)
        q.save(root/'replay_checks.json',dict(methods=methods,all_baselines_exact=True,checkpoint_unchanged=q.digest(checkpoint)==plan['checkpoint']['sha256']))
    q.save(OUT/'replay_checks.json',dict(scenes=checks,checkpoint_unchanged=q.digest(checkpoint)==plan['checkpoint']['sha256']));print('ALL CASE REPLAYS COMPLETE',flush=True)
if __name__=='__main__':main()
