from pathlib import Path
import os,sys,json,hashlib,csv
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';ROOT=HERE.parent;V31=ROOT/'shared_yolov8_motion/rollout_data_v31';V37=ROOT/'gap_matching_ablation_v37'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2))
def write(p,rows):
 if not rows:return
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def verify():
 p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256'];assert sha(p['old_inventory'])==p['old_inventory_sha256']
 for name in ['amendment1','amendment2']:
  if (OUT/f'{name}.json').exists():assert sha(OUT/f'{name}.json')==json.loads((OUT/f'{name}_lock.json').read_text())['sha256']
 if (OUT/'execution_source_lock.json').exists():
  for path,h in json.loads((OUT/'execution_source_lock.json').read_text())['source_sha256'].items():assert sha(path)==h
 if (OUT/'data_lock.json').exists():
  for name,h in json.loads((OUT/'data_lock.json').read_text()).items():assert sha(OUT/name)==h
 for path,h in p['source_sha256'].items():assert sha(path)==h
 for e in p['models']:assert sha(e['path'])==e['sha256']
 return p

def setup():
 for rel in ['modular_bytetrack','modular_bytetrack/ambiguity_recovery','modular_bytetrack/lost_size_study','shared_yolov8_motion/rollout_data_v31','gap_matching_ablation_v37']:sys.path.insert(0,str(ROOT/rel))
 sys.path.insert(0,str(HERE))
