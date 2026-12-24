"""One shared forward,actual-size geometry,two independent cloned NMS calls."""
import config_res as c
import argparse,json,csv,time
import torch,numpy as np,cv2
from ultralytics.utils.nms import non_max_suppression
from id_tracker import Tracker
import contexts,runtime

def tag(seed,size):return f's{seed}_r{size}'
def method(seed,size,g):return tag(seed,size)+f'_g{round(g*100):03d}'
def letterbox(path,size):
    image=cv2.imread(str(path))
    if image is None:raise FileNotFoundError(path)
    h,w=image.shape[:2];scale=min(size/h,size/w);rw,rh=round(w*scale),round(h*scale);left,top=(size-rw)//2,(size-rh)//2
    canvas=np.full((size,size,3),114,np.uint8);canvas[top:top+rh,left:left+rw]=cv2.resize(image,(rw,rh))
    tensor=torch.from_numpy(canvas[...,::-1].copy()).permute(2,0,1).float()[None]/255
    return tensor,dict(width=w,height=h,sx=rw/w,sy=rh/h,left=left,top=top)

def virtual320(tr,size):
    q=320/size
    return dict(tr,sx=tr['sx']*q,sy=tr['sy']*q,left=tr['left']*q,top=tr['top']*q)

def decode(pred,tr,floor):
    det=non_max_suppression(pred.clone(),conf_thres=floor,iou_thres=.7,classes=[0],max_det=1000)[0]
    b=det[:,:5].cpu().numpy().copy();b[:,[0,2]]=(b[:,[0,2]]-tr['left'])/tr['sx'];b[:,[1,3]]=(b[:,[1,3]]-tr['top'])/tr['sy']
    b[:,[0,2]]=np.clip(b[:,[0,2]],0,tr['width']);b[:,[1,3]]=np.clip(b[:,[1,3]],0,tr['height'])
    return b[(b[:,2:4]>b[:,:2]).all(1)]

def pseudo_export(root,kind,identity,scene,chunks):
    target=root/'detection_eval'/kind/'MOT17/trackers'/identity/'data'/f'{scene}.txt';target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('w',newline='') as f:
        writer=csv.writer(f)
        for frame,boxes in enumerate(chunks,1):
            for rank,(x,y,x2,y2,score) in enumerate(boxes,1):writer.writerow([frame,rank,x,y,x2-x,y2-y,score,1,-1,-1])
    c.save(target.with_suffix('.json'),dict(prediction_sha256=c.digest(target),IDs_are_per_frame_box_rank_not_tracking=True))

def infer(phase,seed,size,gammas):
    root=c.OUT/'tracking'/phase;identity=tag(seed,size);sha=c.digest(c.checkpoint(seed));marker=root/'inference'/f'{identity}.json'
    if marker.exists():
        d=json.loads(marker.read_text());assert d['checkpoint_sha256']==sha and d['gammas']==gammas
        return d['methods']
    m,meta=c.load(c.checkpoint(seed));m.eval().requires_grad_(False);inventory=[];times=[];checks=[]
    def score(a,b):return m.identity_logits(torch.from_numpy(a)[:,None,:],torch.from_numpy(b)[None,:,:]).cpu().numpy()
    for scene,info in c.split(phase).items():
        trackers={g:Tracker(info['fps'],g,score) for g in gammas};histories={g:{} for g in gammas};exports={g:[] for g in gammas}
        maps={};track_chunks=[];ap_chunks=[];offsets=[0];ap_offsets=[0];start=time.perf_counter();forward_seconds=0.
        for frame in range(1,info['validation_frames']+1):
            original=info['first_original_frame']+frame-1;tensor,tr=letterbox(c.DATA/scene/'img1'/f'{original:06d}.jpg',size)
            with torch.no_grad():
                tick=time.perf_counter();raw=m.detector(tensor);forward_seconds+=time.perf_counter()-tick;p3=m.features[0].detach().clone()
                pred=raw[0] if isinstance(raw,(tuple,list)) else raw;unchanged=pred.clone()
                boxes=decode(pred,tr,.1);ap=decode(pred,tr,.001);assert torch.equal(pred,unchanged),'NMS mutated raw predictions'
                if size==320 and frame==1:
                    oldtensor,_=c.BASE.prior.source.image_runtime.letterbox(c.DATA/scene/'img1'/f'{original:06d}.jpg');torch.testing.assert_close(tensor,oldtensor,rtol=0,atol=0)
                norm=boxes[:,:4].copy();norm[:,[0,2]]=(norm[:,[0,2]]*tr['sx']+tr['left'])/size;norm[:,[1,3]]=(norm[:,[1,3]]*tr['sy']+tr['top'])/size
                vectors=m.descriptors(p3,torch.from_numpy(norm).float()).cpu().numpy() if len(boxes) else np.empty((0,64),np.float32)
                for g,t in trackers.items():
                    centres,_=runtime.correction_centers(m,t,histories[g],maps,p3,virtual320(tr,size),info['fps'],1.)
                    out=t.update(boxes,vectors,centres);contexts.observe(t,boxes,histories[g])
                    for f,tid,x,y,x2,y2,s in out:exports[g].append([f,tid,x,y,x2-x,y2-y,s,-1,-1,-1])
                    inventory.append(dict(sequence=scene,variant=method(seed,size,g),frame=frame,detections=len(boxes),outputs=len(out)))
                maps[frame]=p3;maps={f:v for f,v in maps.items() if frame-f<8}
            track_chunks.append(boxes);ap_chunks.append(ap);offsets.append(offsets[-1]+len(boxes));ap_offsets.append(ap_offsets[-1]+len(ap))
            if frame%150==0:print(phase,identity,scene,frame,flush=True)
        cache=root/'detections'/identity/f'{scene}.npz';cache.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(cache,boxes=np.concatenate(track_chunks),offsets=np.array(offsets),ap_boxes=np.concatenate(ap_chunks),ap_offsets=np.array(ap_offsets))
        pseudo_export(root,'ap',identity,scene,ap_chunks);pseudo_export(root,'track_floor',identity,scene,track_chunks)
        if size==320:
            oldroot=c.V11/'results/tracking'/phase
            oldcache=np.load(oldroot/'detections'/f'expanded_ES_s{seed}'/f'{scene}.npz')
            np.testing.assert_array_equal(np.concatenate(track_chunks),oldcache['boxes']);np.testing.assert_array_equal(offsets,oldcache['offsets'])
        for g in gammas:
            target=root/'MOT17/trackers'/method(seed,size,g)/'data'/f'{scene}.txt';target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('w',newline='') as f:csv.writer(f).writerows(exports[g])
            c.save(target.with_suffix('.json'),dict(prediction_sha256=c.digest(target),checkpoint_sha256=sha,detections_sha256=c.digest(cache),size=size,gamma=g))
            if size==320:
                old=c.V11/'results/tracking'/phase/'MOT17/trackers'/f'expanded_ES_s{seed}_g{round(g*100):03d}'/'data'/f'{scene}.txt'
                np.testing.assert_array_equal(np.asarray(exports[g]),np.loadtxt(old,delimiter=','))
                checks.append(dict(scene=scene,gamma=g,exports_exact_V11=True))
        seconds=time.perf_counter()-start;times.append(dict(seed=seed,size=size,scene=scene,frames=info['validation_frames'],seconds=seconds,detector_forward_seconds=forward_seconds,
            experimental_FPS=info['validation_frames']/seconds,tracking_branches=len(gammas),AP_NMS_is_extra_diagnostic_work=True))
    c.write(root/'frame_inventory'/f'{identity}.csv',inventory);c.write(root/'timing'/f'{identity}.csv',times)
    methods=[method(seed,size,g) for g in gammas]
    c.save(marker,dict(methods=methods,gammas=gammas,checkpoint_sha256=sha,size=size,raw_prediction_not_mutated_by_two_NMS=True,
        actual_size_geometry=True,reference320_checks=checks,one_shared_forward_per_frame=True))
    return methods

def main(phase,seed):
    c.freeze();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1)
    if phase=='validation':jobs={s:sorted({0.,c.GAMMAS[seed]}) for s in c.SIZES}
    else:
        frozen=json.loads((c.OUT/'selection_frozen.json').read_text());path=c.OUT/'selection'/f'{seed}.json';assert c.digest(path)==frozen[str(seed)]['selection_sha256']
        selection=json.loads(path.read_text());joint=selection['joint']['size'];det=selection['detector']['size']
        jobs={320:sorted({0.,c.GAMMAS[seed]})};jobs[joint]=sorted({0.,c.GAMMAS[seed]});jobs.setdefault(det,[])
    methods=[]
    for size,gammas in sorted(jobs.items()):methods+=infer(phase,seed,size,gammas)
    c.save(c.OUT/f'inference_{phase}_{seed}.json',dict(seed=seed,jobs={str(k):v for k,v in jobs.items()},methods=methods,complete=True))
    print(phase,seed,'INFERENCE COMPLETE',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['validation','evaluation'],required=True);p.add_argument('--seed',type=int,choices=c.SEEDS,required=True);a=p.parse_args();main(a.phase,a.seed)
