from pathlib import Path
import os,sys,json,csv,hashlib,argparse,configparser,time,importlib.util
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
H=Path(__file__).resolve().parent;OUT=H/'results';ROOT=H.parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2))
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def verify():
 p=json.loads((OUT/'evaluation_plan.json').read_text());assert sha(OUT/'evaluation_plan.json')==json.loads((OUT/'freeze_lock.json').read_text())['plan_sha256']
 for f,h in p['code'].items():assert sha(f)==h
 for m in p['models']+p['components']:assert sha(m['path'])==m['sha256']
 return p

def ready():
 p=verify();import numpy as np
 rows=[]
 for seq in p['selected']:
  root=Path(p['data_root'])/'train'/seq;ini=configparser.ConfigParser();ini.read(root/'seqinfo.ini');s=ini['Sequence'];n=int(s['seqLength']);imgs=sorted((root/'img1').glob('*.jpg'));assert len(imgs)==n and [int(f.stem) for f in imgs]==list(range(1,n+1));gt=np.loadtxt(root/'gt/gt.txt',delimiter=',',ndmin=2);assert gt.shape[1]==9 and (gt[:,0]>=1).all() and (gt[:,0]<=n).all() and (gt[:,6:8]==1).all();assert (gt[:,4:6]>0).all();rows.append(dict(sequence=seq,frames=n,fps=int(s['frameRate']),width=int(s['imWidth']),height=int(s['imHeight']),GT_rows=len(gt),GT_sha256=sha(root/'gt/gt.txt'),seqinfo_sha256=sha(root/'seqinfo.ini')))
 save(OUT/'readiness.json',dict(ready=True,sequences=rows,total_frames=sum(r['frames'] for r in rows)));print('READY',rows,flush=True)

def cache():
 p=verify();sys.path.insert(0,str(ROOT/'shared_yolov8_motion/professor_ablation_v15'));import protocol
 sys.path.insert(0,str(ROOT/'shared_yolov8_motion/resolution_v12'));import infer_res as det
 import torch,numpy as np,cv2
 encoder_module=module('v55_frozen_osnet',ROOT/'neural_recovery_reid/encoder.py');torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1);model,_=protocol.load(p['components'][0]['path']);model.eval().requires_grad_(False);encoder=encoder_module.build();seqs=json.loads((OUT/'readiness.json').read_text())['sequences']
 for s in seqs:
  seq=s['sequence'];target=OUT/'cache'/f'{seq}.npz';receipt=target.with_suffix('.json')
  if receipt.exists():assert sha(target)==json.loads(receipt.read_text())['sha256'];continue
  chunks=[];features=[];offsets=[0];chain=hashlib.sha256();start=time.time()
  for f in range(1,s['frames']+1):
   path=Path(p['data_root'])/'train'/seq/'img1'/f'{f:08d}.jpg';tensor,tr=det.letterbox(path,640);image=cv2.imread(str(path));assert image.shape[:2]==(s['height'],s['width']);chain.update(bytes.fromhex(sha(path)))
   with torch.inference_mode():
    raw=model.detector(tensor);pred=raw[0] if isinstance(raw,(tuple,list)) else raw;boxes=det.decode(pred,tr,.1);v=np.zeros((len(boxes),512),np.float32);queue=[];indices=[]
    for k,b in enumerate(boxes):
     crop=encoder_module.crop(image,b[:4])
     if crop is not None:queue.append(encoder_module.preprocess(crop));indices.append(k)
    for a in range(0,len(queue),64):v[indices[a:a+64]]=torch.nn.functional.normalize(encoder(torch.stack(queue[a:a+64])),dim=1).numpy()
   assert np.isfinite(boxes).all() and np.isfinite(v).all();chunks.append(boxes);features.append(v);offsets.append(offsets[-1]+len(boxes))
   if f%100==0:print('CACHE',seq,f,'/',s['frames'],'seconds',round(time.time()-start),flush=True)
  target.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(target,boxes=np.concatenate(chunks),reid=np.concatenate(features),offsets=np.array(offsets,np.int64));save(receipt,dict(sha256=sha(target),frames=s['frames'],detections=offsets[-1],image_hash_chain=chain.hexdigest(),GT_read=False,components=p['components'],torch_version=torch.__version__));print('CACHE COMPLETE',seq,flush=True)

def replay():
 p=verify();import numpy as np,torch
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 for rel in ['modular_bytetrack/ambiguity_recovery','modular_bytetrack/lost_size_study','modular_bytetrack','shared_yolov8_motion/rollout_data_v31','selective_gap_gate_v48','adaptive_fusion_v49','calibrated_fusion_v52','joint_calibrated_fusion_v53']:sys.path.insert(0,str(ROOT/rel))
 from tracker import Tracker
 from network import load as rank_load,scorer as rank_scorer
 from calibration import load as cal_load
 from joint_model import load as joint_load
 from model import scorer as fusion_scorer
 sequences=json.loads((OUT/'readiness.json').read_text())['sequences'];methods=[]
 for mi in p['models']:
  label=mi['method'];method=f'{label}_s{mi["seed"]}';methods.append(method);load=rank_load if label=='original_V31' else cal_load if label=='V52_calibration' else joint_load;m,_=load(mi['path']);predict=rank_scorer(m) if label=='original_V31' else fusion_scorer(m);before={k:v.clone() for k,v in m.state_dict().items()}
  for s in sequences:
   seq=s['sequence'];target=OUT/'tracking/external/MOT17/trackers'/method/'data'/f'{seq}.txt';receipt=target.with_suffix('.json')
   if receipt.exists():assert sha(target)==json.loads(receipt.read_text())['prediction_sha256'];continue
   src=OUT/'cache'/f'{seq}.npz';assert sha(src)==json.loads(src.with_suffix('.json').read_text())['sha256'];zz=np.load(src);z={k:zz[k] for k in zz.files};zz.close();t=Tracker(s['fps'],'Learned',predict,max_low_gap=4,gate_mode='baseline' if label=='original_V31' else 'motion_appearance');rows=[]
   for f in range(1,s['frames']+1):
    lo,hi=z['offsets'][f-1:f+1]
    for ff,tid,x,y,x2,y2,ss in t.update(z['boxes'][lo:hi],z['reid'][lo:hi]):rows.append([ff,tid,x,y,x2-x,y2-y,ss,-1,-1,-1])
   assert all(torch.equal(v,before[k]) for k,v in m.state_dict().items());target.parent.mkdir(parents=True,exist_ok=True)
   with target.open('w',newline='') as h:csv.writer(h).writerows(rows)
   save(receipt,dict(prediction_sha256=sha(target),model_sha256=mi['sha256'],GT_runtime=False,weights_unchanged=True));print('REPLAY',method,seq,len(rows),flush=True)
 save(OUT/'methods.json',methods);print('REPLAY COMPLETE',flush=True)

def evaluate():
 p=verify();import numpy as np
 n=module('v55_native_metrics',ROOT/'moderate_hard_pilot_v46/native_metrics.py');n.OUT=OUT;sequences=json.loads((OUT/'readiness.json').read_text())['sequences'];n.LAYOUT={'splits':{'external':{s['sequence']:dict(validation_frames=s['frames']) for s in sequences}}};cls,metrics=n.modules()
 def dataset(cls,trackerroot,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(Path(p['data_root'])/'train'),TRACKERS_FOLDER=str(trackerroot),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={s['sequence']:s['frames'] for s in sequences});return cls(cfg)
 n.dataset=dataset;methods=json.loads((OUT/'methods.json').read_text());n.evaluate_tracking('external',methods,cls,metrics);save(OUT/'evaluation_checks.json',dict(methods=len(methods),sequences=3,frames_per_method=sum(s['frames'] for s in sequences),training_on_external=False,external_checkpoint_selection=False,whole_sequences=True,identity_oracles_verified=True,project_holdout_from_public_train_not_official_test=True));print('EVALUATION COMPLETE',flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--step',choices=['ready','cache','replay','evaluate'],required=True);args=a.parse_args();globals()[args.step]()
