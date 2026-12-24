import settings_velocity as s
from network_velocity import load
from runtime_five import centres
import torch,numpy as np,collections,json

def main():
 torch.set_num_threads(1);m,_=load(s.OUT/'models/s20261201/best.pt');m.eval().requires_grad_(False);rows=[]
 for phase in ['validation','evaluation']:
  for scene,info in s.split(phase).items():
   z=np.load(s.cache_path(phase,scene));t=s.Tracker(info['fps'],0,None);counts=collections.Counter();outputs=[]
   for f in range(1,info['validation_frames']+1):
    for tr in t.tracks:
     if tr.confirmed and len(tr.history)>=5 and 1<=f-tr.last_seen<=8:counts[f-tr.last_seen]+=1
    p,_=centres(t,f,info['fps'],'MLP',m);b=z['boxes'][z['offsets'][f-1]:z['offsets'][f]];out=t.update(b,np.zeros((len(b),64),np.float32),p);outputs.extend([[ff,tid,x,y,x2-x,y2-y,score,-1,-1,-1] for ff,tid,x,y,x2,y2,score in out])
   a=np.array(outputs,float);b=np.loadtxt(s.OUT/'tracking'/phase/'MOT17/trackers/s20261201_r640_MLP/data'/f'{scene}.txt',delimiter=',',ndmin=2);assert a.shape==b.shape and a.tobytes()==b.tobytes()
   for g in range(1,9):rows.append(dict(phase=phase,scene=scene,elapsed=g,queries=counts[g],replay_exact=True))
 s.write(s.OUT/'runtime_horizon_exposure.csv',rows);print('HORIZON EXPOSURE EXACT REPLAYS COMPLETE')
if __name__=='__main__':main()
