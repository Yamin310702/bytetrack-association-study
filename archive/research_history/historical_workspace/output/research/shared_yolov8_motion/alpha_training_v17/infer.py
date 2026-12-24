"""Matched train/inference alpha plus same-checkpoint OFF diagnostic."""
import alpha_config as q
import infer_res as io
from id_tracker import Tracker
import contexts,runtime
import torch,numpy as np,json,csv,argparse,time
from pathlib import Path
def name(seed,alpha):return f's{seed}_r640_a{round(alpha*100):03d}'
def reuse_reference(phase,entries):
    root=q.OUT/'arms/a100/tracking'/phase;root.mkdir(parents=True,exist_ok=True);source=q.source.OUT/'arms/joint/tracking'/phase
    for sub in ['detections','detection_eval','MOT17']:
        target=root/sub
        if not target.exists():target.symlink_to(source/sub,target_is_directory=True)
    methods=[name(s,a) for s in q.SEEDS for a in [0.,1.]]
    q.save(root/'inference.json',dict(phase=phase,training_alpha=1.,methods=methods,detector_jobs=[[s,640] for s in q.SEEDS],reused_archive=True,scale_exactly_once=True,checkpoint_hashes={str(r['seed']):r['sha256'] for r in entries}))
    print(phase,'alpha1 reference archive reused',flush=True)
def main(phase,alpha):
    q.freeze();frozen=json.loads((q.OUT/'training_frozen.json').read_text());entries=[r for r in frozen if r['alpha']==alpha]
    for r in entries:assert q.digest(Path(r['path']))==r['sha256']
    if phase=='evaluation':
        selection=json.loads((q.OUT/'selection.json').read_text());assert q.digest(q.OUT/'selection.json')==json.loads((q.OUT/'selection_frozen.json').read_text())['sha256'];assert alpha in {1.,selection['selected_alpha']}
    if alpha==1:reuse_reference(phase,entries);return
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);io.cv2.setNumThreads(1)
    root=q.OUT/'arms'/q.arm(alpha)/'tracking'/phase;methods=[];audits=[]
    for entry in entries:
        seed=entry['seed'];m,_=q.source.load(Path(entry['path']));m.eval().requires_grad_(False);assert q.source.detector_hash(m)==entry['detector_sha256'];methods.extend([name(seed,0.),name(seed,alpha)])
        for scene,info in q.source.reference.split(phase).items():
            trackers={a:Tracker(info['fps'],0,None) for a in [0.,alpha]};history={a:{} for a in trackers};exports={a:[] for a in trackers};maps={};chunks=[];apchunks=[];offsets=[0];apoffsets=[0]
            for frame in range(1,info['validation_frames']+1):
                original=info['first_original_frame']+frame-1;tensor,tr=io.letterbox(q.source.reference.DATA/scene/'img1'/f'{original:06d}.jpg',640)
                with torch.no_grad():
                    raw=m.detector(tensor);p3=m.features[0].detach().clone();pred=raw[0] if isinstance(raw,(tuple,list)) else raw;copy=pred.clone();boxes=io.decode(pred,tr,.1);ap=io.decode(pred,tr,.001);assert torch.equal(pred,copy)
                    for a,t in trackers.items():
                        centers,aa=runtime.correction_centers(m,t,history[a],maps,p3,io.virtual320(tr,640),info['fps'],a);out=t.update(boxes,np.zeros((len(boxes),64),np.float32),centers);contexts.observe(t,boxes,history[a])
                        exports[a].extend([[f,tid,x,y,x2-x,y2-y,s,-1,-1,-1] for f,tid,x,y,x2,y2,s in out])
                        audits.append(dict(seed=seed,scene=scene,variant=name(seed,a),frame=frame,eligible=len(aa),mean_correction_pixels=float(np.mean([r['correction_pixels'] for r in aa])) if aa else 0,outputs=len(out)))
                    maps[frame]=p3;maps={f:p for f,p in maps.items() if frame-f<8}
                chunks.append(boxes);apchunks.append(ap);offsets.append(offsets[-1]+len(boxes));apoffsets.append(apoffsets[-1]+len(ap))
                if frame%150==0:print(phase,'train alpha',alpha,seed,scene,frame,flush=True)
            identity=f's{seed}_r640';cache=root/'detections'/identity/f'{scene}.npz';cache.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(cache,boxes=np.concatenate(chunks),offsets=np.array(offsets),ap_boxes=np.concatenate(apchunks),ap_offsets=np.array(apoffsets))
            io.pseudo_export(root,'ap',identity,scene,apchunks);io.pseudo_export(root,'track_floor',identity,scene,chunks)
            for a,rows in exports.items():
                target=root/'MOT17/trackers'/name(seed,a)/'data'/f'{scene}.txt';target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('w',newline='') as f:csv.writer(f).writerows(rows)
                q.save(target.with_suffix('.json'),dict(prediction_sha256=q.digest(target),checkpoint_sha256=entry['sha256'],train_alpha=alpha,inference_alpha=a))
    q.write(root/'motion_audit.csv',audits);q.save(root/'inference.json',dict(phase=phase,training_alpha=alpha,methods=methods,detector_jobs=[[s,640] for s in q.SEEDS],reused_archive=False,scale_exactly_once=True,off_on_share_detections=True,raw_NMS_not_mutated=True,checkpoint_hashes={str(r['seed']):r['sha256'] for r in entries}));print(phase,'train alpha',alpha,'INFERENCE COMPLETE',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--phase',choices=['validation','evaluation'],required=True);a.add_argument('--alpha',type=float,choices=q.ALPHAS,required=True);x=a.parse_args();main(x.phase,x.alpha)
