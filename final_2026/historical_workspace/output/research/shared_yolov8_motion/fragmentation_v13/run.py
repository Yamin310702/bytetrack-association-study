"""Controlled low-score continuity sweep; no synthetic/prediction-only outputs."""
from pathlib import Path
import sys,types,argparse,json,csv,time
HERE=Path(__file__).resolve().parent;V12=HERE.parent/'resolution_v12';sys.path.insert(0,str(V12))
import config_res as c
import infer_res as prior
import torch,numpy as np
import contexts,runtime
from dataclasses import replace
OUT=HERE/'results';SEED=20261202;SIZE=640;GAMMA=.2
save,write,digest=c.save,c.write,c.digest
SOURCE=c.source.V10/'id_tracker.py'

def tracker_class():
    code=SOURCE.read_text();anchor='1<=self.frame-t.last_seen-1<=1';assert code.count(anchor)==1
    module=types.ModuleType('fragmentation_tracker');module.__file__=str(SOURCE);sys.modules[module.__name__]=module
    exec(compile(code.replace(anchor,'1<=self.frame-t.last_seen-1<=cfg.low_recovery_gap'),str(SOURCE),'exec'),module.__dict__)
    return module.Tracker

def variants():return [dict(name=f'gap{gap}_iou{round(iou*100):02d}',gap=gap,low_iou=iou) for gap in [0,1,2,4,8] for iou in [.3,.4,.5,.6]]
def freeze():
    plan=dict(seed=SEED,input=SIZE,gamma=GAMMA,checkpoint=json.loads((c.OUT/'recommended_tracking.json').read_text())['checkpoint'],
        source_sha256=digest(SOURCE),variants=variants(),baseline='gap1_iou50',
        fixed='V12 chosen checkpoint/detections/high-stage/KF/motion alpha1/birth/lifecycle/identity unchanged. Only low IoU and recovery eligible missed-frame count differ.',
        gap_definition='Missing frames before the current frame: gap1 permits last_seen=t-2; gap0 disables extra recovery but consecutive low stage remains.',
        selection='Validation only: minimum Frag among IDF1>=baseline,HOTA>=baseline,FN<=baseline,FP<=baseline+max(5,10%baselineFP),IDSW<=baseline. Tie higher HOTA,IDF1,lower FN,FP,shorter gap. Baseline fallback included.',
        evaluation='Only baseline and frozen validation winner; no test reselection. Existing development scene windows;not pristine holdout.',
        output='Only boxes matched to actual detections; no emitted Kalman-only boxes to conceal interruptions.',
        split=json.loads((c.OUT/'layout.json').read_text())['splits'])
    path=OUT/'plan.json'
    if path.exists():assert json.loads(path.read_text())==plan
    else:save(path,plan)
    layout=json.loads((c.OUT/'layout.json').read_text());layout['OUT']=str(OUT);save(OUT/'layout.json',layout)
    return plan

def main(phase):
    plan=freeze();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);prior.cv2.setNumThreads(1)
    vv=variants() if phase=='validation' else [v for v in variants() if v['name'] in {'gap1_iou50',json.loads((OUT/'selection.json').read_text())['winner']['variant']}]
    if phase=='evaluation':assert digest(OUT/'selection.json')==json.loads((OUT/'selection_frozen.json').read_text())['sha256']
    assert digest(SOURCE)==plan['source_sha256'];assert digest(Path(plan['checkpoint']['path']))==plan['checkpoint']['sha256']
    Tracker=tracker_class();m,_=c.load(Path(plan['checkpoint']['path']));m.eval().requires_grad_(False)
    root=OUT/'tracking'/phase;all_events=[];inventory=[];times=[]
    def scorer(a,b):return m.identity_logits(torch.from_numpy(a)[:,None,:],torch.from_numpy(b)[None,:,:]).cpu().numpy()
    for scene,info in c.split(phase).items():
        trackers={v['name']:Tracker(info['fps'],GAMMA,scorer) for v in vv};histories={k:{} for k in trackers};exports={k:[] for k in trackers};maps={};start=time.perf_counter()
        for v in vv:
            t=trackers[v['name']];t.config=replace(t.config,low_iou=v['low_iou'],low_recovery_gap=v['gap'],high_iou=v.get('high_iou',.3))
        cache=np.load(c.OUT/'tracking'/phase/'detections'/f's{SEED}_r640'/f'{scene}.npz')
        for frame in range(1,info['validation_frames']+1):
            original=info['first_original_frame']+frame-1;tensor,tr=prior.letterbox(c.DATA/scene/'img1'/f'{original:06d}.jpg',SIZE)
            with torch.no_grad():
                raw=m.detector(tensor);p3=m.features[0].detach().clone();pred=raw[0] if isinstance(raw,(tuple,list)) else raw;boxes=prior.decode(pred,tr,.1)
                expected=cache['boxes'][cache['offsets'][frame-1]:cache['offsets'][frame]];np.testing.assert_array_equal(boxes,expected)
                norm=boxes[:,:4].copy();norm[:,[0,2]]=(norm[:,[0,2]]*tr['sx']+tr['left'])/SIZE;norm[:,[1,3]]=(norm[:,[1,3]]*tr['sy']+tr['top'])/SIZE
                vectors=m.descriptors(p3,torch.from_numpy(norm).float()).cpu().numpy() if len(boxes) else np.empty((0,64),np.float32)
                for name,t in trackers.items():
                    centres,_=runtime.correction_centers(m,t,histories[name],maps,p3,prior.virtual320(tr,SIZE),info['fps'],1.)
                    before=len(t.events);out=t.update(boxes,vectors,centres);contexts.observe(t,boxes,histories[name])
                    all_events.extend(dict(scene=scene,variant=name,**e) for e in t.events[before:])
                    for f,tid,x,y,x2,y2,s in out:exports[name].append([f,tid,x,y,x2-x,y2-y,s,-1,-1,-1])
                    inventory.append(dict(scene=scene,variant=name,frame=frame,detections=len(boxes),outputs=len(out)))
                maps[frame]=p3;maps={f:p for f,p in maps.items() if frame-f<8}
            if frame%100==0:print(phase,scene,frame,flush=True)
        for name in trackers:
            target=root/'MOT17/trackers'/name/'data'/f'{scene}.txt';target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('w',newline='') as f:csv.writer(f).writerows(exports[name])
            save(target.with_suffix('.json'),dict(prediction_sha256=digest(target),checkpoint_sha256=plan['checkpoint']['sha256']))
            if name=='gap1_iou50':
                reference=c.OUT/'tracking'/phase/'MOT17/trackers'/f's{SEED}_r640_g020'/'data'/f'{scene}.txt'
                np.testing.assert_array_equal(np.asarray(exports[name]),np.loadtxt(reference,delimiter=','))
        times.append(dict(scene=scene,seconds=time.perf_counter()-start,frames=info['validation_frames'],branches=len(vv)))
    write(root/'events.csv',all_events);write(root/'inventory.csv',inventory);write(root/'timing.csv',times)
    save(root/'inference.json',dict(methods=list(trackers),all_detections_exact_V12=True,baseline_outputs_exact_V12=True,checkpoint_sha256=plan['checkpoint']['sha256']))
    print(phase,'INFERENCE COMPLETE',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--phase',choices=['validation','evaluation'],required=True);main(a.parse_args().phase)
