"""Matched training/inference-alpha demo, using frozen validation selection."""
import alpha_config as q
import infer_res as io
from id_tracker import Tracker
import contexts,runtime
import torch,numpy as np,cv2,json,csv,argparse,time
from pathlib import Path
def prepare(image):
    h,w=image.shape[:2];ratio=min(640/h,640/w);rw,rh=round(w*ratio),round(h*ratio);left,top=(640-rw)//2,(640-rh)//2
    canvas=np.full((640,640,3),114,np.uint8);canvas[top:top+rh,left:left+rw]=cv2.resize(image,(rw,rh))
    return torch.from_numpy(canvas[...,::-1].copy()).permute(2,0,1).float()[None]/255,dict(width=w,height=h,sx=rw/w,sy=rh/h,left=left,top=top)
def main(a):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1)
    training_alpha=a.train_alpha if a.train_alpha is not None else json.loads((q.OUT/'selection.json').read_text())['selected_alpha'];alpha=0. if a.motion_off else training_alpha
    entry=next(r for r in json.loads((q.OUT/'training_frozen.json').read_text()) if r['alpha']==training_alpha and r['seed']==a.seed);assert q.digest(Path(entry['path']))==entry['sha256']
    m,_=q.source.load(Path(entry['path']));m.eval().requires_grad_(False);cap=cv2.VideoCapture(a.input) if a.input else None
    if cap is not None:assert cap.isOpened()
    fps=(cap.get(cv2.CAP_PROP_FPS) or 30) if cap is not None else a.fps;t=Tracker(fps,0,None);history={};maps={};rows=[];audit=[];frame=0;writer=None;output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    try:
        while not a.max_frames or frame<a.max_frames:
            if cap is not None:ok,image=cap.read()
            else:
                path=Path(a.frames_dir)/f'{a.start_index+frame:06d}.jpg';image=cv2.imread(str(path)) if path.exists() else None;ok=image is not None
            if not ok:break
            frame+=1;tensor,tr=prepare(image)
            with torch.no_grad():
                raw=m.detector(tensor);p3=m.features[0].detach().clone();pred=raw[0] if isinstance(raw,(tuple,list)) else raw;boxes=io.decode(pred,tr,.1)
                centers,details=runtime.correction_centers(m,t,history,maps,p3,io.virtual320(tr,640),fps,alpha)
                for r in details:
                    track=next(x for x in t.tracks if x.id==r['track_id']);kf,_=contexts.next_prediction(track.filter);center=centers.get(track.id,kf[:2]);old=(track.box[:2]+track.box[2:])/2;velocity=(center-old)/((frame-track.last_seen)/fps)
                    audit.append(dict(**r,train_alpha=training_alpha,inference_alpha=alpha,raw_dx=r['dx']/alpha,raw_dy=r['dy']/alpha,predicted_cx=float(center[0]),predicted_cy=float(center[1]),velocity_x_pixels_second=float(velocity[0]),velocity_y_pixels_second=float(velocity[1])))
                out=t.update(boxes,np.zeros((len(boxes),64),np.float32),centers);contexts.observe(t,boxes,history);maps[frame]=p3;maps={f:p for f,p in maps.items() if frame-f<8}
            for f,tid,x,y,x2,y2,score in out:
                rows.append([f,tid,x,y,x2-x,y2-y,score,-1,-1,-1]);color=(int(tid)*67%180+65,int(tid)*97%180+65,int(tid)*31%180+65);cv2.rectangle(image,(int(x),int(y)),(int(x2),int(y2)),color,2);cv2.putText(image,f'ID {tid}',(int(x),max(18,int(y)-5)),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2)
            cv2.rectangle(image,(0,0),(image.shape[1],40),(24,32,43),-1);cv2.putText(image,f'Joint model | train alpha {training_alpha} / infer alpha {alpha} | frame {frame}',(14,27),cv2.FONT_HERSHEY_SIMPLEX,.65,(245,245,245),2)
            if writer is None:writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),fps,(image.shape[1],image.shape[0]));assert writer.isOpened()
            writer.write(image)
    finally:
        if cap is not None:cap.release()
        if writer is not None:writer.release()
    with output.with_suffix('.txt').open('w',newline='') as f:csv.writer(f).writerows(rows)
    q.write(output.with_suffix('.motion.csv'),audit);q.save(output.with_suffix('.json'),dict(train_alpha=training_alpha,inference_alpha=alpha,seed=a.seed,frames=frame,checkpoint_sha256=entry['sha256'],GT_used=False,seconds=time.perf_counter()-start));print(output,frame,'frames')
if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--input');g.add_argument('--frames-dir');p.add_argument('--start-index',type=int,default=1);p.add_argument('--fps',type=float,default=30);p.add_argument('--max-frames',type=int,default=0)
    p.add_argument('--train-alpha',type=float,choices=q.ALPHAS);p.add_argument('--seed',type=int,choices=q.SEEDS,default=q.SEEDS[0]);p.add_argument('--motion-off',action='store_true');p.add_argument('--output',required=True);main(p.parse_args())
