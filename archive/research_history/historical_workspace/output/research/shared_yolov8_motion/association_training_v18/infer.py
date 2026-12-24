import assoc_config as q
import infer_res as io
from id_tracker import Tracker
import contexts,runtime
import torch,numpy as np,json,csv,argparse
from pathlib import Path
def name(seed,alpha):return f's{seed}_r640_a{round(alpha*100):03d}'
def main(phase,arm):
    q.freeze();entries=[r for r in json.loads((q.OUT/'training_frozen.json').read_text()) if r['arm']==arm]
    for r in entries:assert q.digest(Path(r['path']))==r['sha256']
    root=q.OUT/'arms'/arm/'tracking'/phase;root.mkdir(parents=True,exist_ok=True)
    if phase=='evaluation':assert q.digest(q.OUT/'recommendation.json')==json.loads((q.OUT/'recommendation_frozen.json').read_text())['sha256']
    if arm=='A_effective':
        source=q.previous.OUT/'arms/a025/tracking'/phase
        for sub in ['detections','detection_eval','MOT17']:
            if not(root/sub).exists():(root/sub).symlink_to(source/sub,target_is_directory=True)
        q.save(root/'inference.json',dict(methods=[name(s,a) for s in q.SEEDS for a in [0.,.25]],detector_jobs=[[s,640] for s in q.SEEDS],reused_A_archive=True,scale_once=True,checkpoint_hashes={str(r['seed']):r['sha256'] for r in entries}));print(phase,'A reused',flush=True);return
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);io.cv2.setNumThreads(1);methods=[];audit=[]
    for entry in entries:
        seed=entry['seed'];m,_=q.source.load(Path(entry['path']));m.eval().requires_grad_(False);assert q.source.detector_hash(m)==entry['detector_sha256'];methods.extend([name(seed,a) for a in [0.,.25]])
        for scene,info in q.source.reference.split(phase).items():
            tt={a:Tracker(info['fps'],0,None) for a in [0.,.25]};history={a:{} for a in tt};exports={a:[] for a in tt};maps={};chunks=[];aps=[];offsets=[0];apoffsets=[0]
            for frame in range(1,info['validation_frames']+1):
                original=info['first_original_frame']+frame-1;image,tr=io.letterbox(q.source.reference.DATA/scene/'img1'/f'{original:06d}.jpg',640)
                with torch.no_grad():
                    raw=m.detector(image);p3=m.features[0].detach().clone();pred=raw[0] if isinstance(raw,(tuple,list)) else raw;copy=pred.clone();boxes=io.decode(pred,tr,.1);ap=io.decode(pred,tr,.001);assert torch.equal(pred,copy)
                    for alpha,t in tt.items():
                        centers,details=runtime.correction_centers(m,t,history[alpha],maps,p3,io.virtual320(tr,640),info['fps'],alpha);out=t.update(boxes,np.zeros((len(boxes),64),np.float32),centers);contexts.observe(t,boxes,history[alpha]);exports[alpha].extend([[f,tid,x,y,x2-x,y2-y,s,-1,-1,-1] for f,tid,x,y,x2,y2,s in out]);audit.append(dict(seed=seed,scene=scene,variant=name(seed,alpha),frame=frame,eligible=len(details),mean_correction_pixels=float(np.mean([r['correction_pixels'] for r in details])) if details else 0,outputs=len(out)))
                    maps[frame]=p3;maps={f:p for f,p in maps.items() if frame-f<8}
                chunks.append(boxes);aps.append(ap);offsets.append(offsets[-1]+len(boxes));apoffsets.append(apoffsets[-1]+len(ap))
                if frame%150==0:print(phase,arm,seed,scene,frame,flush=True)
            identity=f's{seed}_r640';cache=root/'detections'/identity/f'{scene}.npz';cache.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(cache,boxes=np.concatenate(chunks),offsets=np.array(offsets),ap_boxes=np.concatenate(aps),ap_offsets=np.array(apoffsets));io.pseudo_export(root,'ap',identity,scene,aps);io.pseudo_export(root,'track_floor',identity,scene,chunks)
            for alpha,rows in exports.items():
                file=root/'MOT17/trackers'/name(seed,alpha)/'data'/f'{scene}.txt';file.parent.mkdir(parents=True,exist_ok=True)
                with file.open('w',newline='') as f:csv.writer(f).writerows(rows)
                q.save(file.with_suffix('.json'),dict(prediction_sha256=q.digest(file),checkpoint_sha256=entry['sha256'],training_arm=arm,training_alpha=.25,inference_alpha=alpha))
    q.write(root/'motion_audit.csv',audit);q.save(root/'inference.json',dict(methods=methods,detector_jobs=[[s,640] for s in q.SEEDS],reused_A_archive=False,scale_once=True,same_checkpoint_OFF_ON_same_detections=True,raw_NMS_unchanged=True,checkpoint_hashes={str(r['seed']):r['sha256'] for r in entries}));print(phase,arm,'INFERENCE COMPLETE',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--phase',choices=['validation','evaluation'],required=True);a.add_argument('--arm',choices=q.ARMS,required=True);x=a.parse_args();main(x.phase,x.arm)
