"""Run the new five-position predictor on original video or a JPEG frame directory; no GT."""
from pathlib import Path
import sys,argparse,json,csv,configparser
HERE=Path(__file__).resolve().parent
import settings_five as s
import torch,numpy as np

def main(a):
    root=HERE if a.input_policy=='clipped' else HERE.parent/'five_position_mlp_v24b'
    if a.input_policy=='clipped':
        from network_five import load
        from runtime_five import centres
    else:
        sys.path.insert(0,str(root));from network_unclipped import load
        from runtime_unclipped import centres
    checkpoint=root/'results/models'/f's{a.seed}'/'best.pt';model,_=load(checkpoint);model.eval().requires_grad_(False);plan=json.loads((s.OUT/'plan.json').read_text());detpath=Path(plan['frozen_detector']['path']);assert s.digest(detpath)==plan['frozen_detector']['sha256'];sys.path.insert(0,str(HERE.parent/'association_training_v18'));import assoc_config as q
    import infer_res as io
    cv2=io.cv2;torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1);detector,_=q.source.load(detpath);detector.eval().requires_grad_(False);source=Path(a.input);files=None;cap=None
    if source.is_dir():
        files=sorted(source.glob('*.jpg'))[a.start-1:];conf=configparser.ConfigParser();conf.read(source.parent/'seqinfo.ini');fps=a.fps or conf.getfloat('Sequence','frameRate',fallback=30)
    else:
        cap=cv2.VideoCapture(str(source));assert cap.isOpened();cap.set(cv2.CAP_PROP_POS_FRAMES,a.start-1);fps=a.fps or cap.get(cv2.CAP_PROP_FPS) or 30
    tracker=s.Tracker(fps,0,None);rows=[];writer=None;count=0;output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True)
    while a.max_frames is None or count<a.max_frames:
        if files is not None:
            if count>=len(files):break
            image=cv2.imread(str(files[count]));tensor,tr=io.letterbox(files[count],640)
        else:
            ok,image=cap.read()
            if not ok:break
            h,w=image.shape[:2];factor=min(640/h,640/w);rw,rh=round(w*factor),round(h*factor);left,top=(640-rw)//2,(640-rh)//2;canvas=np.full((640,640,3),114,np.uint8);canvas[top:top+rh,left:left+rw]=cv2.resize(image,(rw,rh));tensor=torch.from_numpy(canvas[...,::-1].copy()).permute(2,0,1).float()[None]/255;tr=dict(width=w,height=h,sx=rw/w,sy=rh/h,left=left,top=top)
        assert image is not None
        with torch.no_grad():raw=detector.detector(tensor);pred=raw[0] if isinstance(raw,(tuple,list)) else raw;boxes=io.decode(pred,tr,.1);predictions,_=centres(tracker,count+1,fps,a.predictor,model)
        out=tracker.update(boxes,np.zeros((len(boxes),64),np.float32),predictions);rows.extend([[f,tid,x,y,x2-x,y2-y,score,-1,-1,-1] for f,tid,x,y,x2,y2,score in out]);count+=1
        for f,tid,x,y,x2,y2,score in out:
            color=(40+(tid*37)%190,40+(tid*71)%190,40+(tid*101)%190);cv2.rectangle(image,(int(x),int(y)),(int(x2),int(y2)),color,2);cv2.putText(image,f'T{tid}',(int(x),max(18,int(y)-5)),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2)
        cv2.putText(image,f'Five-position {a.predictor} | {a.input_policy} | frame {count}',(20,35),cv2.FONT_HERSHEY_SIMPLEX,.85,(25,210,240),2)
        if writer is None:writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'avc1'),fps,(image.shape[1],image.shape[0]));assert writer.isOpened()
        writer.write(image)
    if writer:writer.release()
    if cap:cap.release()
    with output.with_suffix('.txt').open('w',newline='') as f:csv.writer(f).writerows(rows)
    s.save(output.with_suffix('.json'),dict(frames=count,fps=fps,predictor=a.predictor,input_policy=a.input_policy,source=str(source),start=a.start,NN_checkpoint_sha256=s.digest(checkpoint),frozen_detector_sha256=s.digest(detpath),GT_used=False,position_model_parameters=1666,cold_start_and_elapsed_gt8_KF_fallback=True,MLP_only_centre_not_KF_free_tracker=True));print('FIVE POSITION VIDEO COMPLETE',output,count)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--predictor',choices=['KF','CV5','MLP','BLEND'],required=True);p.add_argument('--input-policy',choices=['clipped','unclipped'],default='clipped');p.add_argument('--seed',type=int,choices=s.SEEDS,default=s.SEEDS[0]);p.add_argument('--start',type=int,default=1);p.add_argument('--max-frames',type=int);p.add_argument('--fps',type=float);main(p.parse_args())
