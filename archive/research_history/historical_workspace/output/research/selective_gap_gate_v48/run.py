"""Predeclared gate-only ablation; no GT is passed to tracking or scoring."""
from pathlib import Path
import os,sys,json,csv,hashlib,importlib.util,argparse,time
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results'
for rel in ['modular_bytetrack/ambiguity_recovery','modular_bytetrack/lost_size_study','modular_bytetrack','shared_yolov8_motion/rollout_data_v31']:
 sys.path.insert(0,str(ROOT/rel))
sys.path.insert(0,str(HERE))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False))
def write(p,rows):
 if not rows:return
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def prepare():
 p=json.loads((ROOT/'gt_gate_audit_v47/results/plan.json').read_text())
 p.update(task='Fixed frozen V31/K4 gate-only ablation',date='2026-12-11',modes=['baseline','motion','motion_appearance'],maha4_squared_limit=9.4877,cosine_limit=.8,expansion='original IoU edges OR missing-gap>=1 and Mahalanobis; appearance variant also requires EMA cosine>=0.8. Existing stage eligibility, K4 scope, retention, rewards, birth and features unchanged.',selection='No sweep, no best-seed selection. Previously used development scenes, not independent test. Fixed MLP sees changed candidate counts/margins; distribution shift is a limitation.',GT_usage='Offline evaluation only; not in tracker/scorer',no_intervention=False,training=False)
 p['experiment_code']={str(HERE/f):sha(HERE/f) for f in ['run.py','tracker.py','gate.py']}
 path=OUT/'plan.json'
 if path.exists():assert json.loads(path.read_text())==p,'Locked plan differs'
 else:save(path,p)
 for f,h in p['sources'].items():assert sha(f)==h
 for m in p['models']:assert sha(m['path'])==m['sha256']
 for e in p['inputs']:
  for a,b in [('cache','cache_sha256'),('features','features_sha256'),('GT','GT_sha256')]:assert sha(e[a])==e[b]
 return p

def track(p):
 import numpy as np,torch
 from tracker import Tracker
 from network import load,scorer
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 for e in p['inputs']:
  z=np.load(e['cache']);v=np.load(e['features'])['reid'];fps=e['info']['fps'];frames=e['info']['validation_frames'];scene=e['sequence'];phase=e['phase']
  for m in p['models']:
   model,_=load(m['path']);predict=scorer(model)
   before={k:t.detach().clone() for k,t in model.state_dict().items()}
   for mode in p['modes']:
    variant=f'{mode}_s{m["seed"]}';target=OUT/'tracking'/phase/'MOT17/trackers'/variant/'data'/f'{scene}.txt';meta=target.with_suffix('.json')
    if meta.exists():assert sha(target)==json.loads(meta.read_text())['prediction_sha256'];continue
    t=Tracker(fps,'Learned',predict,max_low_gap=4,gate_mode=mode);rows=[];obs=[];start=time.time()
    for f in range(1,frames+1):
     lo,hi=z['offsets'][f-1:f+1];beg=len(t.events);out=t.update(z['boxes'][lo:hi],v[lo:hi]);index={q['track_id']:q['det_index'] for q in t.events[beg:]}
     for ff,tid,x,y,x2,y2,ss in out:
      rows.append([ff,tid,x,y,x2-x,y2-y,ss,-1,-1,-1]);obs.append([int(ff),int(tid),index[tid]])
    exact=None
    if mode=='baseline':
     if e['reference_kind']=='archive_observations':
      ref=np.load(ROOT/'recovery_failure_audit_v43/results/archive'/scene/f'V31_s{m["seed"]}.npz')['observations'];now=np.asarray(obs,np.int64).reshape(-1,3)
     else:
      ref=np.loadtxt(ROOT/'gap_matching_ablation_v37/results/tracking/validation/MOT17/trackers'/f'g04_V31_s{m["seed"]}'/'data'/f'{scene}.txt',delimiter=',',ndmin=2);now=np.asarray(rows,float).reshape(-1,10)
     assert ref.shape==now.shape and ref.tobytes()==now.tobytes(),('baseline mismatch',scene,m['seed']);exact=True
    assert all(torch.equal(before[k],val) for k,val in model.state_dict().items())
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('w',newline='') as f:csv.writer(f).writerows(rows)
    write(OUT/'gate_events'/variant/f'{scene}.csv',t.gate_stats)
    added=sum(q['added_edges'] for q in t.gate_stats)
    save(meta,dict(prediction_sha256=sha(target),mode=mode,seed=m['seed'],frames=frames,baseline_archive_exact=exact,model_unchanged=True,GT_runtime=False,added_edges=added,seconds=time.time()-start))
    print('DONE',scene,variant,'added',added,'seconds',round(time.time()-start,1),flush=True)

def evaluate(p):
 import numpy as np
 spec=importlib.util.spec_from_file_location('native_eval_v48',ROOT/'moderate_hard_pilot_v46/native_metrics.py');n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n)
 gtroot=OUT/'evaluation_GT';splits={}
 for e in p['inputs']:
  scene=e['sequence'];info=e['info'];splits.setdefault(e['phase'],{})[scene]=info
  gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);first=info['first_original_frame'];gt=gt[(gt[:,0]>=first)&(gt[:,0]<first+info['validation_frames'])].copy();gt[:,0]-=first-1
  d=gtroot/scene/'gt';d.mkdir(parents=True,exist_ok=True);np.savetxt(d/'gt.txt',gt,delimiter=',',fmt='%.10g')
  (d.parent/'seqinfo.ini').write_text(f'[Sequence]\nname={scene}\nimDir=img1\nframeRate={info["fps"]}\nseqLength={info["validation_frames"]}\nimWidth={info["width"]}\nimHeight={info["height"]}\nimExt=.jpg\n')
 cls,metrics=n.modules();n.OUT=OUT;n.LAYOUT={'splits':splits}
 def dataset(cls,trackerroot,split,methods):
  cfg=cls.get_default_dataset_config();cfg.update(GT_FOLDER=str(gtroot),TRACKERS_FOLDER=str(trackerroot),TRACKERS_TO_EVAL=methods,BENCHMARK='MOT17',SPLIT_TO_EVAL='train',SKIP_SPLIT_FOL=True,DO_PREPROC=True,PRINT_CONFIG=False,SEQ_INFO={k:v['validation_frames'] for k,v in split.items()});return cls(cfg)
 n.dataset=dataset
 methods=[f'{mode}_s{m["seed"]}' for mode in p['modes'] for m in p['models']]
 rows=[]
 for phase in splits:
  n.evaluate_tracking(phase,methods,cls,metrics)
  rr=list(csv.DictReader((OUT/'tracking'/phase/'metrics.csv').open()))
  for q in rr:q['phase']=phase
  rows.extend(rr)
 write(OUT/'metrics.csv',rows)
 import statistics
 keys=['IDF1','HOTA','FP','FN','IDSW','Frag'];means=[]
 for phase in splits:
  for scene in list(splits[phase])+['COMBINED_SEQ']:
   for mode in p['modes']:
    rr=[q for q in rows if q['phase']==phase and q['sequence']==scene and q['variant'].startswith(mode+'_s')]
    q=dict(phase=phase,sequence=scene,mode=mode,seeds=len(rr))
    assert len(rr)==3
    for k in keys:q[k]=statistics.mean(float(a[k]) for a in rr)
    means.append(q)
 write(OUT/'means.csv',means)
 checks=[json.loads(f.read_text()) for f in (OUT/'tracking').glob('*/MOT17/trackers/*/data/*.json')]
 save(OUT/'checks.json',dict(runs=len(checks),baseline_archive_exact=sum(q['baseline_archive_exact'] is True for q in checks),all_models_unchanged=all(q['model_unchanged'] for q in checks),GT_runtime=False,training=False,full_sequence_metrics=True,identity_oracles_verified=True,independent_test=False))
 print('EVALUATION COMPLETE',flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--step',choices=['check','track','evaluate','all'],default='all');args=a.parse_args();p=prepare()
 if args.step in ['track','all']:track(p)
 if args.step in ['evaluate','all']:evaluate(p)
