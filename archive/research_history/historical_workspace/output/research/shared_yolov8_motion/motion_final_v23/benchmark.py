"""Local CPU pipeline timing, no rendering/writing; diagnostic, not benchmark leaderboard."""
from pathlib import Path
import sys,json,time,statistics,csv
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';OLD=HERE.parent/'postclip_sequence_v22/results';sys.path.insert(0,str(HERE.parent/'association_training_v18'))
import assoc_config as q
import infer_res as io
import contexts,runtime
from id_tracker import Tracker
import numpy as np,torch

def main():
    plan=json.loads((OUT/'plan.json').read_text());torch.set_num_threads(1);torch.set_num_interop_threads(1);io.cv2.setNumThreads(1);torch.use_deterministic_algorithms(True);model,_=q.source.load(Path(plan['checkpoint']['path']));model.eval().requires_grad_(False);scene='MOT17-02-FRCNN';info=q.source.reference.split('evaluation')[scene];rows=[];nframes=90
    for repeat in range(3):
        for alpha in ([0.,.25] if repeat%2==0 else [.25,0.]):
            tracker=Tracker(info['fps'],0,None);history={};maps={};outputs=[];elapsed=0.
            for frame in range(1,nframes+1):
                tick=time.perf_counter();image,tr=io.letterbox(q.source.reference.DATA/scene/'img1'/f'{info["first_original_frame"]+frame-1:06d}.jpg',640)
                with torch.no_grad():
                    raw=model.detector(image);p3=model.features[0].detach().clone();pred=raw[0] if isinstance(raw,(tuple,list)) else raw;boxes=io.decode(pred,tr,.1);centres,_=runtime.correction_centers(model,tracker,history,maps,p3,io.virtual320(tr,640),info['fps'],alpha);out=tracker.update(boxes,np.zeros((len(boxes),64),np.float32),centres);contexts.observe(tracker,boxes,history);maps[frame]=p3;maps={f:v for f,v in maps.items() if frame-f<8}
                seconds=time.perf_counter()-tick
                if frame>5:elapsed+=seconds
                outputs.extend([[f,tid,x,y,x2-x,y2-y,score,-1,-1,-1] for f,tid,x,y,x2,y2,score in out])
            ref=np.loadtxt(OLD/'arms/original/tracking/evaluation/MOT17/trackers'/f's{plan["seed"]}_r640_a{round(alpha*100):03d}'/'data'/f'{scene}.txt',delimiter=',',ndmin=2);ref=ref[ref[:,0]<=90];a=np.array(outputs,float);assert a.shape==ref.shape and a.tobytes()==ref.tobytes();rows.append(dict(repeat=repeat+1,alpha=alpha,timed_frames=85,seconds=elapsed,FPS=85/elapsed,outputs_exact_archive=True));print('BENCH',repeat+1,alpha,round(85/elapsed,2),flush=True)
    q.write(OUT/'timing.csv',rows);q.save(OUT/'timing.json',dict(scene=scene,original_first_frame=info['first_original_frame'],frame_count=90,warmup_frames=5,repeats=3,CPU_threads=1,model_resolution=640,includes='image read/letterbox+YOLO+decode+motion+KF/Hungarian,not rendering/CSV/model load',results={str(a):dict(mean_FPS=statistics.mean(r['FPS'] for r in rows if r['alpha']==a),min_FPS=min(r['FPS'] for r in rows if r['alpha']==a),max_FPS=max(r['FPS'] for r in rows if r['alpha']==a)) for a in [0.,.25]},limitations='Local hardware/cache/background-load dependent;not official ByteTrack FPS or a confidence interval;fixed90frame excerpt only'))
if __name__=='__main__':main()
