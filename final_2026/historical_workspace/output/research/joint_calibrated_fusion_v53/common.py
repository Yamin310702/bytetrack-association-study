from pathlib import Path
import os,sys,json,csv,hashlib,importlib.util
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';V52=ROOT/'calibrated_fusion_v52';V50=ROOT/'hard_fusion_v50'
for rel in ['modular_bytetrack/ambiguity_recovery','modular_bytetrack/lost_size_study','modular_bytetrack','shared_yolov8_motion/rollout_data_v31','selective_gap_gate_v48','adaptive_fusion_v49','calibrated_fusion_v52']:sys.path.insert(0,str(ROOT/rel))
sys.path.insert(0,str(HERE))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def write(p,rows):
 if not rows:return
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def prepare():
 ref=json.loads((V52/'results/plan.json').read_text());models=[]
 for seed in ref['seeds']:
  path=V52/'results/models/separate'/f's{seed}'/'best.pt';models.append(dict(seed=seed,path=str(path),sha256=sha(path)))
 p=dict(task='Joint motion/appearance/gate/no-match heads plus calibration fine-tuning versus frozen-head calibration-only control',date='2026-12-11',inputs=ref['inputs'],base_groups=ref['base_groups'],hard_data=ref['hard_data'],hard_sha256=ref['hard_sha256'],models=models,seeds=ref['seeds'],arms=['calibration_control','joint_heads'],steps=200,batch=128,head_lr=.00001,calibration_lr=.001,head_anchor_regularizer=.0001,calibration_identity_regularizer=.0001,optimizer='Adam, no decoupled weight decay',initialization='Both arms from identical seed-matched selected V52 separate checkpoint; original trained596head weights and3calibration scalars',sampling='Same200paired batches per seed, each64positive+64verified no-match sampled with replacement from original train queries+124hard contexts; train labels only. Repeated no-match draws are not new examples.',selection='Lowest macro validation CE at0,10,...200 steps including initialization; identical criterion, no tracking-metric tuning; unchanged09/13dev with8no-match contexts',frozen='YOLO/OSNet caches,scalers,KF,gates,assignment,lifecycle fixed. Calibration-control trains3scalars; joint trains596head parameters+3scalars. No gradients through Hungarian or detector.',temperature_range=[.1,10],bias_range=[-5,5],no_guarantee='Joint training may raise FN or worsen tracking despite lower validation loss; reused development data is not independent validation.',fixed_sources={**ref['fixed_sources'],**ref['code']},code={str(HERE/f):sha(HERE/f) for f in ['common.py','joint_model.py','train.py','infer.py']})
 path=OUT/'plan.json'
 if path.exists():assert json.loads(path.read_text())==p,'Locked plan differs'
 else:save(path,p)
 for f,h in p['fixed_sources'].items():assert sha(f)==h
 for m in models:assert sha(m['path'])==m['sha256']
 for e in p['base_groups']:assert sha(e['path'])==e['sha256']
 assert sha(p['hard_data'])==p['hard_sha256']
 for e in p['inputs']:
  for f,k in [('cache','cache_sha256'),('features','features_sha256'),('GT','GT_sha256')]:assert sha(e[f])==e[k]
 return p
