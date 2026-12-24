from pathlib import Path
import json,hashlib,csv,sys,os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';ROOT=HERE.parent;V31=ROOT/'shared_yolov8_motion/rollout_data_v31'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2))
def verify():
 p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256'];assert sha(HERE/'gap_tracker.py')==p['new_tracker_sha256'];assert sha(V31/'tracker.py')==p['original_tracker_sha256']
 for path,h in p['fixed_source_sha256'].items():assert sha(path)==h
 for e in p['models']:assert sha(e['path'])==e['sha256']
 return p

def setup():
 for rel in ['modular_bytetrack','modular_bytetrack/ambiguity_recovery','modular_bytetrack/lost_size_study','shared_yolov8_motion/rollout_data_v31']:sys.path.insert(0,str(ROOT/rel))
 sys.path.insert(0,str(HERE))
def entries(gap,plan):
 return [dict(variant=f'g{gap:02d}_IoU',gap=gap,arm='IoU',seed=None),dict(variant=f'g{gap:02d}_Appearance',gap=gap,arm='Appearance',seed=None)]+[dict(variant=f'g{gap:02d}_V31_s{e["seed"]}',gap=gap,arm='Learned',seed=e['seed'],path=e['path'],sha256=e['sha256']) for e in plan['models']]
