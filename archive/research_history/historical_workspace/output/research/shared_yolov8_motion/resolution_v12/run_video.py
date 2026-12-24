"""Run the validation-selected own shared model; GT is never used here."""
import argparse,json,csv,time
from pathlib import Path
import config_res as c
import torch,numpy as np,cv2
from infer_res import virtual320,decode
from id_tracker import Tracker
import contexts,runtime

def prepare(image,size):
    h,w=image.shape[:2];q=min(size/h,size/w);rw,rh=round(w*q),round(h*q);left,top=(size-rw)//2,(size-rh)//2
    a=np.full((size,size,3),114,np.uint8);a[top:top+rh,left:left+rw]=cv2.resize(image,(rw,rh))
    return torch.from_numpy(a[...,::-1].copy()).permute(2,0,1).float()[None]/255,dict(width=w,height=h,sx=rw/w,sy=rh/h,left=left,top=top)

def main(a):
    preset=json.loads(Path(a.preset).read_text());checkpoint=Path(preset['checkpoint']['path']);assert c.digest(checkpoint)==preset['checkpoint']['sha256']
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True);m,_=c.load(checkpoint);m.eval().requires_grad_(False)
    size=preset['size'];history={};maps={};rows=[];writer=None;cap=None
    if a.input:
        cap=cv2.VideoCapture(a.input)
        if not cap.isOpened():raise ValueError('Cannot open input video')
        fps=cap.get(cv2.CAP_PROP_FPS) or 30
    else:fps=a.fps
    def score(x,y):return m.identity_logits(torch.from_numpy(x)[:,None,:],torch.from_numpy(y)[None,:,:]).cpu().numpy()
    tracker=Tracker(fps,preset.get('gamma',0),score)
    target=Path(a.output);target.parent.mkdir(parents=True,exist_ok=True);frame=0;start=time.perf_counter()
    try:
        while not a.max_frames or frame<a.max_frames:
            if cap is not None:ok,image=cap.read()
            else:
                path=Path(a.frames_dir)/f'{a.start_index+frame:06d}.jpg';image=cv2.imread(str(path)) if path.exists() else None;ok=image is not None
            if not ok:break
            frame+=1;tensor,tr=prepare(image,size)
            with torch.no_grad():
                raw=m.detector(tensor);p3=m.features[0].detach().clone();pred=raw[0] if isinstance(raw,(tuple,list)) else raw;boxes=decode(pred,tr,.1)
                if a.detection_only:out=[[frame,i+1,*b] for i,b in enumerate(boxes)]
                else:
                    norm=boxes[:,:4].copy();norm[:,[0,2]]=(norm[:,[0,2]]*tr['sx']+tr['left'])/size;norm[:,[1,3]]=(norm[:,[1,3]]*tr['sy']+tr['top'])/size
                    vectors=m.descriptors(p3,torch.from_numpy(norm).float()).cpu().numpy() if len(boxes) else np.empty((0,64),np.float32)
                    centres,_=runtime.correction_centers(m,tracker,history,maps,p3,virtual320(tr,size),fps,1.)
                    out=tracker.update(boxes,vectors,centres);contexts.observe(tracker,boxes,history)
                    maps[frame]=p3;maps={f:v for f,v in maps.items() if frame-f<8}
            for f,tid,x,y,x2,y2,s in out:
                rows.append([f,tid,x,y,x2-x,y2-y,s,-1,-1,-1]);color=(70,220,200) if a.detection_only else ((int(tid)*67)%180+65,(int(tid)*97)%180+65,(int(tid)*31)%180+65)
                cv2.rectangle(image,(int(x),int(y)),(int(x2),int(y2)),color,2)
                label=f'{s:.2f}' if a.detection_only else f'ID {int(tid)}'
                cv2.putText(image,label,(int(x),max(18,int(y)-5)),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2)
            cv2.rectangle(image,(0,0),(image.shape[1],40),(22,29,43),-1)
            cv2.putText(image,f'Own shared YOLOv8n | input {size} | frame {frame} | '+('Detection' if a.detection_only else f'Identity gamma {preset["gamma"]}'),(16,27),cv2.FONT_HERSHEY_SIMPLEX,.65,(240,245,250),2)
            if writer is None:
                writer=cv2.VideoWriter(str(target),cv2.VideoWriter_fourcc(*'mp4v'),fps,(image.shape[1],image.shape[0]));assert writer.isOpened()
            writer.write(image)
    finally:
        if cap:cap.release()
        if writer:writer.release()
    with target.with_suffix('.txt').open('w',newline='') as f:csv.writer(f).writerows(rows)
    c.save(target.with_suffix('.json'),dict(frames=frame,seconds=time.perf_counter()-start,size=size,gamma=preset.get('gamma'),checkpoint_sha256=c.digest(checkpoint),GT_used=False,detection_IDs_are_frame_ranks=a.detection_only))
    print(target,frame,'frames')

if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--input');g.add_argument('--frames-dir')
    p.add_argument('--start-index',type=int,default=1);p.add_argument('--fps',type=float,default=30);p.add_argument('--max-frames',type=int,default=0)
    p.add_argument('--preset',default=str(c.OUT/'recommended_tracking.json'));p.add_argument('--output',required=True);p.add_argument('--detection-only',action='store_true');main(p.parse_args())
