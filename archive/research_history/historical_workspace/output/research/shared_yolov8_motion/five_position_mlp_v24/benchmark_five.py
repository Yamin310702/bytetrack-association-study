from pathlib import Path
import sys,json,time,statistics
HERE=Path(__file__).resolve().parent
import settings_five as s
from network_five import load
from runtime_five import centres
import torch,numpy as np

def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);sys.path.insert(0,str(HERE.parent/'association_training_v18'));import assoc_config as q
    import infer_res as io
    io.cv2.setNumThreads(1);torch.use_deterministic_algorithms(True);plan=json.loads((s.OUT/'plan.json').read_text());detector,_=q.source.load(Path(plan['frozen_detector']['path']));detector.eval().requires_grad_(False);model,_=load(s.OUT/'models/s20261201/best.pt');model.eval().requires_grad_(False);scene='MOT17-02-FRCNN';info=s.split('evaluation')[scene];rows=[]
    for repeat in range(2):
        for kind in (['KF','CV5','MLP','BLEND'] if repeat==0 else ['BLEND','MLP','CV5','KF']):
            t=s.Tracker(info['fps'],0,None);outall=[];elapsed=0.
            for frame in range(1,61):
                tick=time.perf_counter();image,tr=io.letterbox(s.DATA/scene/'img1'/f'{info["first_original_frame"]+frame-1:06d}.jpg',640)
                with torch.no_grad():raw=detector.detector(image);pred=raw[0] if isinstance(raw,(tuple,list)) else raw;boxes=io.decode(pred,tr,.1);cc,_=centres(t,frame,info['fps'],kind,model);out=t.update(boxes,np.zeros((len(boxes),64),np.float32),cc)
                if frame>5:elapsed+=time.perf_counter()-tick
                outall.extend([[f,tid,x,y,x2-x,y2-y,score,-1,-1,-1] for f,tid,x,y,x2,y2,score in out])
            ref=np.loadtxt(s.OUT/'tracking/evaluation/MOT17/trackers'/f's20261201_r640_{kind}'/'data'/f'{scene}.txt',delimiter=',',ndmin=2);ref=ref[ref[:,0]<=60];a=np.array(outall,float);assert a.shape==ref.shape and a.tobytes()==ref.tobytes();rows.append(dict(predictor=kind,repeat=repeat+1,timed_frames=55,seconds=elapsed,FPS=55/elapsed,outputs_exact=True));print('FIVE BENCH',kind,repeat+1,round(55/elapsed,2),flush=True)
    s.write(s.OUT/'timing.csv',rows);s.save(s.OUT/'timing.json',dict(scene=scene,input_policy='clipped',NN_seed=20261201,CPU_threads=1,frames_per_repeat=60,warmup=5,repeats=2,results={k:dict(mean_FPS=statistics.mean(r['FPS'] for r in rows if r['predictor']==k)) for k in ['KF','CV5','MLP','BLEND']},includes='Image read/letterbox+fixedYOLO+decode+centre prediction+owntracking;excludes rendering/writing/model-load',limitations='Local CPU/cache/load dependent;60frame excerpt,not officialFPS or significance result'))
if __name__=='__main__':main()
