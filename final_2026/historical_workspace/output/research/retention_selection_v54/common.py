from pathlib import Path
import os,sys,json,csv,hashlib,importlib.util
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';V53=ROOT/'joint_calibrated_fusion_v53';V52=ROOT/'calibrated_fusion_v52'
for rel in ['modular_bytetrack/ambiguity_recovery','modular_bytetrack/lost_size_study','modular_bytetrack','shared_yolov8_motion/rollout_data_v31','selective_gap_gate_v48','adaptive_fusion_v49','calibrated_fusion_v52','joint_calibrated_fusion_v53']:sys.path.insert(0,str(ROOT/rel))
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
 ref=json.loads((V53/'results/plan.json').read_text());audit=json.loads((ROOT/'gt_gate_audit_v47/results/plan.json').read_text());full=[]
 for e in audit['inputs']:
  if e['phase']!='train_development_full':continue
  e=dict(e);old=next(q for q in ref['inputs'] if q['sequence']==e['sequence']);e['selection_first_frame']=old['info']['validation_frames']+1;full.append(e)
 p=dict(task='Later-development-window checkpoint selection with positive-CE retention constraint; unchanged deterministic V53 joint training path',date='2026-12-11',inputs=ref['inputs'],selection_inputs=full,models=ref['models'],seeds=ref['seeds'],base_groups=ref['base_groups'],hard_data=ref['hard_data'],hard_sha256=ref['hard_sha256'],steps=ref['steps'],head_lr=ref['head_lr'],calibration_lr=ref['calibration_lr'],head_anchor_regularizer=ref['head_anchor_regularizer'],calibration_identity_regularizer=ref['calibration_identity_regularizer'],arms=['unconstrained','retention'],generator=ref['models'][0],selection='Use only later04/05/11windows after original first-half training bounds. Unconstrained minimizes macroCE; retention minimizes same macroCE among checkpoints with positiveCE<=step0positiveCE+1e-6. Both include step0. Same weight path and0,10,...200candidate steps.',scope='Later windows were previously inspected in project; these are new selection roles within reused development data, not independent validation. No09/13labels used to select checkpoints in this stage. Same people can cross temporal boundary.',GT_usage='Offline query labels after GT-free decisions only; never fed to scorer/assignment. Same conservative V49ownership rules.',fixed_sources={**ref['fixed_sources'],**ref['code']},code={str(HERE/f):sha(HERE/f) for f in ['common.py','collect.py','train.py']})
 path=OUT/'plan.json'
 if path.exists():assert json.loads(path.read_text())==p,'Locked plan differs'
 else:save(path,p)
 for f,h in p['fixed_sources'].items():assert sha(f)==h
 for m in p['models']:assert sha(m['path'])==m['sha256']
 for e in p['base_groups']:assert sha(e['path'])==e['sha256']
 assert sha(p['hard_data'])==p['hard_sha256']
 for e in p['inputs']+p['selection_inputs']:
  for f,k in [('cache','cache_sha256'),('features','features_sha256'),('GT','GT_sha256')]:assert sha(e[f])==e[k]
 return p
