"""Post-hoc appearance-only diagnostic. Original V32 artifacts remain untouched."""
from pathlib import Path
import sys,json,csv,hashlib,os,importlib.util
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';BASE=HERE.parent;ROOT=BASE.parent
spec=importlib.util.spec_from_file_location('locked_external_run',BASE/'run.py');source=importlib.util.module_from_spec(spec);spec.loader.exec_module(source)
def main():
 plan=source.verify();import torch,numpy as np
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 for rel in ['modular_bytetrack','modular_bytetrack/ambiguity_recovery','modular_bytetrack/lost_size_study','shared_yolov8_motion/rollout_data_v31']:sys.path.insert(0,str(ROOT/rel))
 from tracker import Tracker
 seqs=json.loads((BASE/'results/readiness.json').read_text())['sequences'];checks=[]
 def zero(p,q):return np.zeros(p.shape[:2],np.float32),np.zeros(len(q),np.float32)
 for info in seqs:
  seq=info['sequence'];p=OUT/'trackers/Appearance_only/data'/f'{seq}.txt';cache=BASE/'results/cache'/f'{seq}.npz';h=source.digest(cache);assert h==json.loads(cache.with_suffix('.json').read_text())['sha256'];z=np.load(cache);t=Tracker(info['fps'],'Appearance');control=Tracker(info['fps'],'Learned',zero);rows=[];inventory=[]
  for f in range(1,info['frames']+1):
   lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi];out=t.update(d,v)
   if f<=100:
    ref=control.update(d,v);assert np.array(out,float).shape==np.array(ref,float).shape and np.array(out,float).tobytes()==np.array(ref,float).tobytes();assert t.events==control.events
   rows.extend([[ff,tid,x,y,x2-x,y2-y,ss,-1,-1,-1] for ff,tid,x,y,x2,y2,ss in out]);inventory.append([f,int(hi-lo),len(out)])
   if f%300==0:print('APPEARANCE',seq,f,'/',info['frames'],flush=True)
  p.parent.mkdir(parents=True,exist_ok=True)
  with p.open('w',newline='') as hfile:csv.writer(hfile).writerows(rows)
  with p.with_suffix('.frames.csv').open('w',newline='') as hfile:w=csv.writer(hfile);w.writerow(['frame','detections','outputs']);w.writerows(inventory)
  source.save(p.with_suffix('.json'),dict(prediction_sha256=source.digest(p),cache_sha256=h,frames=info['frames'],outputs=len(rows),GT_used=False,arm='Appearance',no_MLP=True,cosine_prior=.8,high_only_EMA=True,fps=info['fps'],retention=t.config.max_missed));checks.append(dict(sequence=seq,zero_residual_MLP_output_and_events_byte_exact_first100frames=True));print('APPEARANCE COMPLETE',seq,len(rows),flush=True)
 source.verify();source.save(OUT/'tracking_complete.json',dict(methods=1,sequences=3,frames=3609,zero_residual_parity_frames=300,checks=checks,GT_used=False))
if __name__=='__main__':main()
