from pathlib import Path
import os,sys,json,hashlib,csv,importlib.util
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';V48=ROOT/'selective_gap_gate_v48'
for rel in ['modular_bytetrack/ambiguity_recovery','modular_bytetrack/lost_size_study','modular_bytetrack','shared_yolov8_motion/rollout_data_v31','selective_gap_gate_v48']:sys.path.insert(0,str(ROOT/rel))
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
 ref=json.loads((V48/'results/plan.json').read_text());old=json.loads((ROOT/'shared_yolov8_motion/rollout_data_v31/results/plan.json').read_text());inputs=[]
 for e in ref['inputs']:
  e=dict(e);e['phase']='train' if e['sequence'] in old['training_windows'] else 'validation'
  if e['phase']=='train':e['info']=old['training_windows'][e['sequence']]
  inputs.append(e)
 p=dict(task='Train separate motion/appearance heads and learned sigmoid fusion with no-match head',date='2026-12-11',inputs=inputs,seeds=[20261201,20261202,20261203],arms=['fixed','adaptive'],generator=ref['models'][0],epochs=30,patience=5,lr=.001,weight_decay=.0001,batch=128,gate='V48 motion_appearance, same K4 eligibility',GT_usage='Offline labels after frozen GT-free rollout only; no GT in inference',labels='Conservative unique GT-IoU owner, recent two observations and last high/gallery owner must agree. Unknown candidate labels excluded. No-match only if every allowed candidate is known and none is target.',split='Original training first halves of04/05/11 only. Validation09/13 development windows reused for epoch selection; not independent test.',selection='Epoch zero included; minimum validation listwise CE, early stopping5. No tracking-based tuning, no threshold sweep.',training_windows=old['training_windows'],code={str(HERE/f):sha(HERE/f) for f in ['common.py','model.py','collect.py','train.py','infer.py']},fixed_sources={**ref['sources'],**ref['experiment_code']})
 path=OUT/'plan.json'
 if path.exists():assert json.loads(path.read_text())==p,'Plan changed'
 else:save(path,p)
 for f,h in p['fixed_sources'].items():assert sha(f)==h
 assert sha(p['generator']['path'])==p['generator']['sha256']
 for e in inputs:
  for f,k in [('cache','cache_sha256'),('features','features_sha256'),('GT','GT_sha256')]:assert sha(e[f])==e[k]
 return p
