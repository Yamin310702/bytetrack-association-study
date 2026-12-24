from pathlib import Path
import os,sys,json,csv,hashlib,importlib.util
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';V49=ROOT/'adaptive_fusion_v49'
for rel in ['modular_bytetrack/ambiguity_recovery','modular_bytetrack/lost_size_study','modular_bytetrack','shared_yolov8_motion/rollout_data_v31','selective_gap_gate_v48','adaptive_fusion_v49']:sys.path.insert(0,str(ROOT/rel))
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
 ref=json.loads((V49/'results/plan.json').read_text());inventory=json.loads((V49/'results/inventory.json').read_text());models=[]
 for seed in ref['seeds']:
  path=V49/'results/models/adaptive'/f's{seed}'/'best.pt';models.append(dict(seed=seed,path=str(path),sha256=sha(path)))
 p=dict(task='Train-only learned-policy hard-example collection then paired old-control versus hard replay fine-tuning',date='2026-12-11',seeds=ref['seeds'],inputs=ref['inputs'],base_groups=inventory,models=models,arms=['old_control','hard_replay'],epochs=10,lr=.0001,batch=128,weight_decay=.0001,init='Seed-matched selected V49 adaptive checkpoint; fixed original scaler',loss='Unweighted listwise CE; data sampling is the intervention',selection='Minimum macro validation CE: 0.5 mean positive CE + 0.5 mean verified no-match CE. Same for both arms; epoch0 retained. Tiny reused dev no-match subset, not independent evidence.',sampling='Same 15023 draws/epoch and same old order. Replace up to floor(10% N) control slots by hard rows, at most4 draws per hard row per epoch. Other slots exact. No synthetic boxes, no GT candidate insertion.',hard_definition='Actual allowed candidate contexts from 3 frozen V49 learned-policy rollouts, training first halves only. Keep known no-match, mixed-person, actual other-GT selection, uncovered missed positive; same conservative ownership as V49. Exact contexts deduplicated versus original and mined; at most1 context per(scene,anchor,stage,30-frame block,primary hard kind). Blocks are not independent identities.',GT_usage='Offline labels and data selection only; never passed to scorer/assignment; observed and plain numeric outputs must match',validation_use='09/13 are unchanged development validation only, not mined for training',fixed_sources={**ref['code'],**ref['fixed_sources']},code={str(HERE/f):sha(HERE/f) for f in ['common.py','logic.py','collect.py','train.py','infer.py']})
 path=OUT/'plan.json'
 if path.exists():assert json.loads(path.read_text())==p,'Locked plan differs'
 else:save(path,p)
 for f,h in p['fixed_sources'].items():assert sha(f)==h
 for m in models:assert sha(m['path'])==m['sha256']
 for e in inventory:assert sha(e['path'])==e['sha256']
 for e in p['inputs']:
  for a,b in [('cache','cache_sha256'),('features','features_sha256'),('GT','GT_sha256')]:assert sha(e[a])==e[b]
 return p
