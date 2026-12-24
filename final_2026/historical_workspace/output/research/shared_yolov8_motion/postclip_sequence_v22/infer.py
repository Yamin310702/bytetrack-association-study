import clip_config as c
import infer_res as io
from id_tracker import Tracker
import contexts,runtime
import torch,numpy as np,json,csv,argparse
from pathlib import Path
from assignment import iou_matrix

def postclip(boxes):
    b=np.asarray(boxes);order=np.argsort(-b[:,4],kind='stable').tolist();keep=[]
    while order:
        k=order.pop(0);keep.append(k)
        if order:
            ov=iou_matrix(b[[k],:4],b[order,:4])[0];order=[j for j,v in zip(order,ov) if v<=.7]
    return b[sorted(keep)].copy()
def exact(a,b):assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
def name(seed,alpha):return f's{seed}_r640_a{round(alpha*100):03d}'
def main(phase,seed):
    plan=json.loads((c.OUT/'plan.json').read_text());assert seed in c.SEEDS
    if phase=='evaluation':assert c.digest(c.OUT/'recommendation.json')==json.loads((c.OUT/'recommendation_frozen.json').read_text())['sha256']
    assert c.digest(Path(plan['checkpoints'][str(seed)]['path']))==plan['checkpoints'][str(seed)]['sha256'];root=c.OUT/'arms/postclip/tracking'/phase;marker=root/'completion'/f's{seed}.json'
    if marker.exists():print('ALREADY COMPLETE',phase,seed);return
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);io.cv2.setNumThreads(1)
    model,_=c.q.source.load(Path(plan['checkpoints'][str(seed)]['path']));model.eval().requires_grad_(False);audit=[];scenes=[]
    for scene,info in c.q.source.reference.split(phase).items():
        old=c.OUT/'arms/original/tracking'/phase;z=np.load(old/'detections'/f's{seed}_r640'/f'{scene}.npz');tt={a:Tracker(info['fps'],0,None) for a in c.ALPHAS};hist={a:{} for a in tt};plain=Tracker(info['fps'],0,None);ph={};maps={};exports={a:[] for a in tt};plainout=[];chunks=[];aps=[];offsets=[0];apoffsets=[0]
        for frame in range(1,info['validation_frames']+1):
            original=info['first_original_frame']+frame-1;image,tr=io.letterbox(c.q.source.reference.DATA/scene/'img1'/f'{original:06d}.jpg',640)
            with torch.no_grad():
                raw=model.detector(image);p3=model.features[0].detach().clone();pred=raw[0] if isinstance(raw,(list,tuple)) else raw;b=io.decode(pred,tr,.1);ap=io.decode(pred,tr,.001)
                exact(b,z['boxes'][z['offsets'][frame-1]:z['offsets'][frame]]);exact(ap,z['ap_boxes'][z['ap_offsets'][frame-1]:z['ap_offsets'][frame]])
                centres,_=runtime.correction_centers(model,plain,ph,maps,p3,io.virtual320(tr,640),info['fps'],.25);out=plain.update(b,np.zeros((len(b),64),np.float32),centres);contexts.observe(plain,b,ph);plainout.extend(out)
                bp=postclip(b);app=postclip(ap);assert all(tuple(v) in {tuple(x) for x in b} for v in bp)
                for alpha,t in tt.items():
                    centers,details=runtime.correction_centers(model,t,hist[alpha],maps,p3,io.virtual320(tr,640),info['fps'],alpha);out=t.update(bp,np.zeros((len(bp),64),np.float32),centers);contexts.observe(t,bp,hist[alpha]);exports[alpha].extend(out);audit.append(dict(scene=scene,seed=seed,alpha=alpha,frame=frame,original_detections=len(b),postclip_detections=len(bp),eligible_motion_rows=len(details),outputs=len(out)))
                maps[frame]=p3;maps={f:p for f,p in maps.items() if frame-f<8}
            chunks.append(bp);aps.append(app);offsets.append(offsets[-1]+len(bp));apoffsets.append(apoffsets[-1]+len(app))
            if frame%150==0:print(phase,seed,scene,frame,flush=True)
        reference=np.loadtxt(old/'MOT17/trackers'/name(seed,.25)/'data'/f'{scene}.txt',delimiter=',',ndmin=2);reference=reference[:,[0,1,2,3,4,5,6]].copy();reference[:,4]+=reference[:,2];reference[:,5]+=reference[:,3]
        # Archive xywh subtraction/readdition can round geometry; compare exact serialized MOT rows instead.
        def mot(rows):return [[f,t,x,y,x2-x,y2-y,s,-1,-1,-1] for f,t,x,y,x2,y2,s in rows]
        actual=np.array(mot(plainout),float);expected=np.loadtxt(old/'MOT17/trackers'/name(seed,.25)/'data'/f'{scene}.txt',delimiter=',',ndmin=2);exact(actual,expected)
        cache=root/'detections'/f's{seed}_r640'/f'{scene}.npz';cache.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(cache,boxes=np.concatenate(chunks),offsets=np.array(offsets),ap_boxes=np.concatenate(aps),ap_offsets=np.array(apoffsets));io.pseudo_export(root,'ap',f's{seed}_r640',scene,aps);io.pseudo_export(root,'track_floor',f's{seed}_r640',scene,chunks)
        for alpha,rows in exports.items():
            file=root/'MOT17/trackers'/name(seed,alpha)/'data'/f'{scene}.txt';file.parent.mkdir(parents=True,exist_ok=True)
            with file.open('w',newline='') as f:csv.writer(f).writerows(mot(rows))
            c.save(file.with_suffix('.json'),dict(prediction_sha256=c.digest(file),checkpoint_sha256=plan['checkpoints'][str(seed)]['sha256'],alpha=alpha,postclip_NMS=.7,motion_recomputed_from_changed_history=True))
        scenes.append(dict(scene=scene,all_raw_detections_AP_byte_exact=True,original_full_alpha025_replay_MOT_byte_exact=True,postclip_detection_sha256=c.digest(cache)))
    c.write(root/'audit'/f's{seed}.csv',audit);c.save(marker,dict(seed=seed,phase=phase,scenes=scenes,checkpoint_unchanged=c.digest(Path(plan['checkpoints'][str(seed)]['path']))==plan['checkpoints'][str(seed)]['sha256']));print('POSTCLIP INFERENCE COMPLETE',phase,seed,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['validation','evaluation'],required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();main(a.phase,a.seed)
