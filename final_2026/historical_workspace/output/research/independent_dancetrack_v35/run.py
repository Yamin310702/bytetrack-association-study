"""Locked external inference. Never read GT during detection/tracking."""
from pathlib import Path
import sys,json,hashlib,csv,time,os,argparse,importlib.util
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';ROOT=HERE.parent
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(4*1024*1024):h.update(b)
 return h.hexdigest()
def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2))
def verify():
 plan=json.loads((OUT/'holdout_plan.json').read_text());lock=json.loads((OUT/'freeze_lock.json').read_text());assert digest(OUT/'holdout_plan.json')==lock['plan_sha256']
 for r in plan['models']+plan['components']:assert digest(r['path'])==r['sha256']
 for p,h in plan['source_code_sha256'].items():assert digest(p)==h
 assert json.loads((OUT/'readiness.json').read_text())['ready'];return plan

def cache():
 plan=verify();sys.path.insert(0,str(ROOT/'shared_yolov8_motion/resolution_v12'));import infer_res as det
 import torch,numpy as np,cv2
 spec=importlib.util.spec_from_file_location('external_osnet',ROOT/'neural_recovery_reid/encoder.py');enc=importlib.util.module_from_spec(spec);spec.loader.exec_module(enc)
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1)
 sys.path.insert(0,str(ROOT/'shared_yolov8_motion/professor_ablation_v15'));import protocol as detector_protocol
 model,_=detector_protocol.load(plan['components'][0]['path']);model.eval().requires_grad_(False);encoder=enc.build();seqs=json.loads((OUT/'readiness.json').read_text())['sequences'][PARTITION::2]
 for s in seqs:
  seq=s['sequence'];p=OUT/'cache'/f'{seq}.npz';meta=p.with_suffix('.json')
  if meta.exists():
   m=json.loads(meta.read_text());assert digest(p)==m['sha256'];print('CACHE VERIFIED',seq,flush=True);continue
  chunks=[];features=[];offsets=[0];start=time.time();imagehash=hashlib.sha256()
  for f in range(1,s['frames']+1):
   path=Path(plan['local_dataset_root'])/'val'/seq/'img1'/f'{f:08d}.jpg';tensor,tr=det.letterbox(path,640);image=cv2.imread(str(path));assert image.shape[:2]==(s['height'],s['width']);imagehash.update(bytes.fromhex(digest(path)))
   with torch.inference_mode():
    raw=model.detector(tensor);pred=raw[0] if isinstance(raw,(tuple,list)) else raw;boxes=det.decode(pred,tr,.1);v=np.zeros((len(boxes),512),np.float32);queue=[];indices=[]
    for k,b in enumerate(boxes):
     crop=enc.crop(image,b[:4])
     if crop is not None:queue.append(enc.preprocess(crop));indices.append(k)
    for a in range(0,len(queue),64):v[indices[a:a+64]]=torch.nn.functional.normalize(encoder(torch.stack(queue[a:a+64])),dim=1).numpy()
   assert np.isfinite(boxes).all() and np.isfinite(v).all();chunks.append(boxes);features.append(v);offsets.append(offsets[-1]+len(boxes))
   if f%100==0:print('CACHE',seq,f,'/',s['frames'],'seconds',round(time.time()-start),'boxes',offsets[-1],flush=True)
  p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,boxes=np.concatenate(chunks),reid=np.concatenate(features),offsets=np.array(offsets,dtype=np.int64));tmp.replace(p)
  save(meta,dict(sha256=digest(p),frames=s['frames'],detections=offsets[-1],image_sha256_chain=imagehash.hexdigest(),components=plan['components'],GT_read=False,seconds=time.time()-start));print('CACHE COMPLETE',seq,flush=True)

def replay():
 plan=verify();import torch,numpy as np
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 for rel in ['modular_bytetrack','modular_bytetrack/ambiguity_recovery','modular_bytetrack/lost_size_study','shared_yolov8_motion/rollout_data_v31']:sys.path.insert(0,str(ROOT/rel))
 from tracker import Tracker
 from network import load,scorer
 seqs=json.loads((OUT/'readiness.json').read_text())['sequences'];entries=[dict(method='IoU_KF',arm='IoU',seed=None),dict(method='Appearance_only',arm='Appearance',seed=None)]+[dict(method=f"{e['method']}_s{e['seed']}",arm='Learned',**{k:v for k,v in e.items() if k!='method'}) for e in plan['models']]
 
 if PARTITION==0:save(OUT/'methods.json',entries)
 for ei,entry in enumerate(entries):
  score=scorer(load(entry['path'])[0]) if entry['arm']=='Learned' else None
  for si,s in enumerate(seqs):
   if (ei*len(seqs)+si)%4!=PARTITION:continue
   seq=s['sequence'];p=OUT/'trackers'/entry['method']/'data'/f'{seq}.txt';meta=p.with_suffix('.json');cache=OUT/'cache'/f'{seq}.npz';assert digest(cache)==json.loads(cache.with_suffix('.json').read_text())['sha256']
   if meta.exists():assert digest(p)==json.loads(meta.read_text())['prediction_sha256'];continue
   z=np.load(cache);assert len(z['offsets'])==s['frames']+1;t=Tracker(s['fps'],entry['arm'],score);rows=[];inventory=[]
   for f in range(1,s['frames']+1):
    lo,hi=z['offsets'][f-1:f+1];out=t.update(z['boxes'][lo:hi],z['reid'][lo:hi]);rows.extend([[ff,tid,x,y,x2-x,y2-y,ss,-1,-1,-1] for ff,tid,x,y,x2,y2,ss in out]);inventory.append([f,int(hi-lo),len(out)])
    if f%300==0:print('TRACKING',entry['method'],seq,f,'/',s['frames'],flush=True)
   p.parent.mkdir(parents=True,exist_ok=True)
   with p.open('w',newline='') as h:csv.writer(h).writerows(rows)
   with p.with_suffix('.frames.csv').open('w',newline='') as h:w=csv.writer(h);w.writerow(['frame','detections','outputs']);w.writerows(inventory)
   save(meta,dict(prediction_sha256=digest(p),cache_sha256=digest(cache),frames=s['frames'],outputs=len(rows),GT_used=False,model=entry,fps=s['fps'],retention=t.config.max_missed));print('TRACKING COMPLETE',entry['method'],seq,'rows',len(rows),flush=True)
 verify();save(OUT/'completion'/f'replay_partition{PARTITION}.json',dict(partition=PARTITION,GT_used=False,complete=True))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--step',choices=['cache','replay'],required=True);p.add_argument('--partition',type=int,required=True);a=p.parse_args();PARTITION=a.partition;assert 0<=PARTITION<(2 if a.step=='cache' else 4);globals()[a.step]()
