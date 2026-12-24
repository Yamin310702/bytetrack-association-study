"""Shared frozen-detector forward reused; same-checkpoint motion off/on."""
import protocol as q
import infer_res as io
from id_tracker import Tracker
import contexts,runtime
import torch,numpy as np,json,csv,argparse,time
from pathlib import Path

def tag(seed):return f's{seed}_r640'
def name(seed,alpha):return tag(seed)+f'_a{round(alpha*100):03d}'
def main(phase,arm):
    q.freeze();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);io.cv2.setNumThreads(1)
    frozen=json.loads((q.OUT/'checkpoints_frozen.json').read_text());entries=[r for r in frozen if r['arm']==arm];models={};groups={}
    for r in entries:
        assert q.digest(Path(r['path']))==r['sha256'];m,_=q.load(Path(r['path']));m.eval().requires_grad_(False);assert q.detector_hash(m)==r['detector_sha256'];models[r['seed']]=m;groups.setdefault(r['detector_sha256'],[]).append(r['seed'])
    root=q.OUT/'arms'/arm/'tracking'/phase;methods=[];audit=[];times=[]
    for detsha,seeds in groups.items():
        detector_model=models[seeds[0]];variants=[(s,a) for s in seeds for a in ([0.] if arm=='det_only' else [0.,1.])];methods.extend(name(s,a) for s,a in variants)
        for scene,info in q.reference.split(phase).items():
            trackers={(s,a):Tracker(info['fps'],0,None) for s,a in variants};history={v:{} for v in variants};exports={v:[] for v in variants};maps={};boxes_all=[];ap_all=[];offsets=[0];ap_offsets=[0];start=time.perf_counter()
            for frame in range(1,info['validation_frames']+1):
                original=info['first_original_frame']+frame-1;tensor,tr=io.letterbox(q.reference.DATA/scene/'img1'/f'{original:06d}.jpg',640)
                with torch.no_grad():
                    raw=detector_model.detector(tensor);p3=detector_model.features[0].detach().clone();pred=raw[0] if isinstance(raw,(tuple,list)) else raw;copy=pred.clone();boxes=io.decode(pred,tr,.1);ap=io.decode(pred,tr,.001);assert torch.equal(pred,copy)
                    for variant,t in trackers.items():
                        seed,alpha=variant;centres,motionaudit=runtime.correction_centers(models[seed],t,history[variant],maps,p3,io.virtual320(tr,640),info['fps'],alpha)
                        out=t.update(boxes,np.zeros((len(boxes),64),np.float32),centres);contexts.observe(t,boxes,history[variant])
                        for f,tid,x,y,x2,y2,score in out:exports[variant].append([f,tid,x,y,x2-x,y2-y,score,-1,-1,-1])
                        audit.append(dict(scene=scene,variant=name(seed,alpha),frame=frame,eligible=len(motionaudit),mean_correction_pixels=float(np.mean([r['correction_pixels'] for r in motionaudit])) if motionaudit else 0,outputs=len(out)))
                    maps[frame]=p3;maps={f:p for f,p in maps.items() if frame-f<8}
                boxes_all.append(boxes);ap_all.append(ap);offsets.append(offsets[-1]+len(boxes));ap_offsets.append(ap_offsets[-1]+len(ap))
                if frame%150==0:print(phase,arm,seeds,scene,frame,flush=True)
            for seed in seeds:
                identity=tag(seed);cache=root/'detections'/identity/f'{scene}.npz';cache.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(cache,boxes=np.concatenate(boxes_all),offsets=np.array(offsets),ap_boxes=np.concatenate(ap_all),ap_offsets=np.array(ap_offsets))
                io.pseudo_export(root,'ap',identity,scene,ap_all);io.pseudo_export(root,'track_floor',identity,scene,boxes_all)
            for (seed,alpha),out in exports.items():
                target=root/'MOT17/trackers'/name(seed,alpha)/'data'/f'{scene}.txt';target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('w',newline='') as f:csv.writer(f).writerows(out)
                q.save(target.with_suffix('.json'),dict(prediction_sha256=q.digest(target),checkpoint_sha256=q.digest(q.path(arm,seed)),alpha=alpha,detector_sha256=detsha))
            if arm=='frozen_motion':
                reference=np.asarray(exports[(seeds[0],0.)])
                for seed in seeds:np.testing.assert_array_equal(reference,np.asarray(exports[(seed,0.)]))
            times.append(dict(detector_sha256=detsha,scene=scene,seeds=str(seeds),frames=info['validation_frames'],seconds=time.perf_counter()-start))
    q.write(root/'motion_audit.csv',audit);q.write(root/'timing.csv',times)
    q.save(root/'inference.json',dict(arm=arm,phase=phase,methods=methods,detector_jobs=[[s,640] for s in q.SEEDS],motion_off_on_share_detections=True,raw_NMS_input_unchanged=True,GT_used=False,checkpoint_hashes={str(r['seed']):r['sha256'] for r in entries},unique_detector_forwards=len(groups)))
    print(phase,arm,'INFERENCE COMPLETE',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--phase',choices=['validation','evaluation'],required=True);a.add_argument('--arm',choices=q.ARMS,required=True);x=a.parse_args();main(x.phase,x.arm)
