"""Instrument unchanged matcher, reproduce archives, isolate first correction fork."""
import causal_config as q
import infer_res as io
import contexts,runtime
import json,csv,copy,types,sys,argparse
from pathlib import Path
import torch,numpy as np

def tracker_class():
    path=Path(q.freeze()['source_tracker']);code=path.read_text();anchor='            for i,j in pairs:update_track(pool[i],indices[j],stage_name,overlap[i,j])';assert code.count(anchor)==1
    injected="            self.trace.append(dict(stage=stage_name,minimum=minimum,track_ids=[t.id for t in pool],det_indices=list(indices),predictions=[predictions[t.id].tolist() for t in pool],iou=overlap.tolist(),allowed=(overlap>=minimum).tolist(),pairs=[[pool[i].id,int(indices[j])] for i,j in pairs]))\n"
    code=code.replace(anchor,injected+anchor);m=types.ModuleType('causal_v16_tracker');m.__file__=str(path);sys.modules[m.__name__]=m;exec(compile(code,str(path),'exec'),m.__dict__);return m.Tracker
def exact(a,b):return a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
def state(t):
    return dict(frame=t.frame,next_id=t.next_id,tracks=[dict(id=x.id,state=x.state,confirmed=x.confirmed,last_seen=x.last_seen,box=x.box.tolist(),x=x.filter.x.tolist(),P=x.filter.P.tolist(),R=x.filter.R.tolist(),history=[[f,b.tolist(),s] for f,b,s in x.history]) for x in t.tracks])
def canonical(t):return json.dumps(state(t),sort_keys=True,separators=(',',':'))
def semantic(events):return sorted((e['track_id'],e['det_index'],'birth' if e['stage']=='birth' else 'update') for e in events)
def update(t,boxes,centers):
    t.trace=[];start=len(t.events);out=t.update(boxes,np.zeros((len(boxes),64),np.float32),centers);return out,t.events[start:]
def convert(out):return [[f,tid,x,y,x2-x,y2-y,s,-1,-1,-1] for f,tid,x,y,x2,y2,s in out]
def name(seed,mode):return f'joint_s{seed}_{mode}'
def main(seed):
    plan=q.freeze();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);io.cv2.setNumThreads(1)
    entry=next(r for r in plan['checkpoints'] if r['seed']==seed);assert q.digest(Path(entry['path']))==entry['sha256'];m,_=q.source.load(Path(entry['path']));m.eval().requires_grad_(False);T=tracker_class();cases=[]
    root=q.OUT/'tracking/evaluation'
    for scene,info in plan['splits'].items():
        off=T(info['fps'],0,None);on=T(info['fps'],0,None);trackers={'off':off,'on':on};histories={'off':{},'on':{}};exports={'off':[],'on':[]};maps={};fork=None;stage_only=[];different_frames=[]
        z=np.load(q.source.OUT/'arms/joint/tracking/evaluation/detections'/f's{seed}_r640'/f'{scene}.npz')
        for frame in range(1,info['validation_frames']+1):
            original=info['first_original_frame']+frame-1;tensor,tr=io.letterbox(q.source.reference.DATA/scene/'img1'/f'{original:06d}.jpg',640)
            with torch.no_grad():
                raw=m.detector(tensor);p3=m.features[0].detach().clone();pred=raw[0] if isinstance(raw,(tuple,list)) else raw;boxes=io.decode(pred,tr,.1)
                assert exact(boxes,z['boxes'][z['offsets'][frame-1]:z['offsets'][frame]])
                before_off=copy.deepcopy(off) if fork is None else None;before_history=copy.deepcopy(histories['off']) if fork is None else None
                same_before=canonical(off)==canonical(on) if fork is None else False
                centers,audit=runtime.correction_centers(m,on,histories['on'],maps,p3,io.virtual320(tr,640),info['fps'],1.)
                out0,e0=update(off,boxes,{});out1,e1=update(on,boxes,centers)
                s0,s1=semantic(e0),semantic(e1)
                if fork is None and s0==s1:
                    assert same_before and canonical(off)==canonical(on)
                    if sorted((e['track_id'],e['det_index'],e['stage']) for e in e0)!=sorted((e['track_id'],e['det_index'],e['stage']) for e in e1):stage_only.append(frame)
                if fork is None and s0!=s1:
                    assert same_before;before_off.trace=[];local=[]
                    for tid,center in sorted(centers.items()):
                        one=copy.deepcopy(before_off);_,eo=update(one,boxes,{tid:center});drop=copy.deepcopy(before_off);_,ed=update(drop,boxes,{k:v for k,v in centers.items() if k!=tid})
                        local.append(dict(track_id=tid,alone_equals_full_on=semantic(eo)==s1,alone_changes_off=semantic(eo)!=s0,removing_restores_off=semantic(ed)==s0,alone_events=eo,drop_events=ed))
                    a=copy.deepcopy(before_off);b=copy.deepcopy(before_off);oa,ea=update(a,boxes,{});ob,eb=update(b,boxes,centers)
                    assert semantic(ea)==s0 and semantic(eb)==s1 and canonical(a)==canonical(off) and canonical(b)==canonical(on)
                    fork=dict(seed=seed,scene=scene,frame=frame,original_frame=original,prestate_exact=True,prestate=state(before_off),centers={str(k):v.tolist() for k,v in centers.items()},motion_audit=audit,
                        detections=boxes.tolist(),off_events=e0,on_events=e1,off_trace=off.trace,on_trace=on.trace,single_correction_controls=local,stage_only_prefix_frames=stage_only,
                        isolated_no_correction_matches_off=True,isolated_full_correction_matches_on=True,checkpoint_sha256=entry['sha256'])
                    trackers['skip_first']=a;trackers['pulse_first']=b;histories['skip_first']=copy.deepcopy(before_history);histories['pulse_first']=copy.deepcopy(before_history)
                    exports['skip_first']=list(exports['off'])+convert(oa);exports['pulse_first']=list(exports['off'])+convert(ob)
                    contexts.observe(a,boxes,histories['skip_first']);contexts.observe(b,boxes,histories['pulse_first'])
                    print(seed,scene,'FIRST FORK',frame,'original',original,flush=True)
                elif fork is not None:
                    for mode in ['skip_first','pulse_first']:
                        t=trackers[mode];cc,_=runtime.correction_centers(m,t,histories[mode],maps,p3,io.virtual320(tr,640),info['fps'],1.) if mode=='skip_first' else ({},[])
                        out,ee=update(t,boxes,cc);exports[mode].extend(convert(out));contexts.observe(t,boxes,histories[mode])
                exports['off'].extend(convert(out0));exports['on'].extend(convert(out1));contexts.observe(off,boxes,histories['off']);contexts.observe(on,boxes,histories['on'])
                if s0!=s1:different_frames.append(frame)
                maps[frame]=p3;maps={f:v for f,v in maps.items() if frame-f<8}
            if frame%150==0:print(seed,scene,frame,flush=True)
        if fork is None:
            fork=dict(seed=seed,scene=scene,frame=None,original_frame=None,no_semantic_fork=True)
            exports['skip_first']=list(exports['on']);exports['pulse_first']=list(exports['off'])
        fork['later_semantic_difference_frames']=different_frames;q.save(q.OUT/'cases'/f's{seed}_{scene}.json',fork);cases.append(dict(seed=seed,scene=scene,frame=fork['frame'],original_frame=fork['original_frame'],different_frames=len(different_frames)))
        for mode,rows in exports.items():
            path=root/'MOT17/trackers'/name(seed,mode)/'data'/f'{scene}.txt';path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('w',newline='') as f:csv.writer(f).writerows(rows)
            q.save(path.with_suffix('.json'),dict(prediction_sha256=q.digest(path),checkpoint_sha256=entry['sha256']))
            if mode in ['off','on']:
                archive=q.source.OUT/'arms/joint/tracking/evaluation/MOT17/trackers'/f's{seed}_r640_a{100 if mode=="on" else 0:03d}'/'data'/f'{scene}.txt'
                assert exact(np.asarray(rows,dtype=float),np.loadtxt(archive,delimiter=',').reshape(-1,10))
    q.save(q.OUT/f'replay_s{seed}.json',dict(cases=cases,off_on_full_exports_exact_V15=True,all_detections_exact_V15=True,checkpoint_sha256=entry['sha256'],GT_used_in_inference=False))
    print(seed,'CAUSAL REPLAY COMPLETE',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,choices=q.SEEDS,required=True);main(a.parse_args().seed)
