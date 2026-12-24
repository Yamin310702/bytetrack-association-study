from pathlib import Path
import sys,os,json,csv,hashlib,importlib.util
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
os.environ.setdefault('YOLO_CONFIG_DIR','/private/tmp/v67_yolo');os.environ['YOLO_AUTOINSTALL']='false'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';V66=ROOT/'epoch4_adaptive_fusion_v66';V58=ROOT/'yolo_unfreeze_v58';SHARED=ROOT/'shared_yolov8_motion';WARM=SHARED/'alpha_training_v17/results/models/a025_s20261201/final.pt';ENCODER=ROOT/'neural_recovery_reid';DATA=ROOT.parent.parent/'data/external/dancetrack_unseen_v67'
SELECTED=['dancetrack0008','dancetrack0012','dancetrack0015']
for rel in ['modular_bytetrack/yolov8n_study/deps','modular_bytetrack/ambiguity_recovery','modular_bytetrack/lost_size_study','modular_bytetrack','shared_yolov8_motion/rollout_data_v31','selective_gap_gate_v48','epoch4_adaptive_fusion_v66']:sys.path.insert(0,str(ROOT/rel))
sys.path.insert(0,str(HERE))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def write(p,rows):
 if not rows:return
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def verify():
 p=json.loads((OUT/'frozen_plan.json').read_text());assert sha(OUT/'frozen_plan.json')==json.loads((OUT/'freeze_lock.json').read_text())['sha256']
 for r in p['models']+p['detectors']+p['components']:assert sha(r['path'])==r['sha256']
 for file,h in p['sources'].items():assert sha(file)==h
 for file,h in p['code'].items():assert sha(HERE/file)==h
 return p
