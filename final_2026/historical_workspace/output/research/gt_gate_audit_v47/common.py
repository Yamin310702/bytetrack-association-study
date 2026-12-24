from pathlib import Path
import os,sys,json,hashlib,csv
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[name]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results'
os.environ['MPLCONFIGDIR']=str(HERE/'.mplconfig')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2))
def write(p,rows):
 rows=list(rows)
 if not rows:return
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def setup():
 for rel in reversed(['gap_matching_ablation_v37','shared_yolov8_motion/rollout_data_v31','modular_bytetrack','modular_bytetrack/lost_size_study','modular_bytetrack/ambiguity_recovery']):sys.path.insert(0,str(ROOT/rel))
 sys.path.insert(0,str(HERE))
def prepare():
 a=json.loads((ROOT/'recovery_failure_audit_v43/results/plan.json').read_text());b=json.loads((ROOT/'moderate_hard_pilot_v46/results/plan.json').read_text());v37=json.loads((ROOT/'gap_matching_ablation_v37/results/plan.json').read_text());inputs=[]
 for e in a['inputs']:
  e=dict(e);e['phase']='train_development_full';e['reference_kind']='archive_observations';e['images']=str(Path(e['GT']).parent.parent/'img1');inputs.append(e)
 for e in b['inputs']:
  e=dict(e);e['phase']='validation_development_half';e['reference_kind']='numeric_tracking';e['images']=str(Path(e['GT']).parent.parent/'img1');inputs.append(e)
 sources=dict(b['sources']);sources[str(ROOT/'modular_bytetrack/lost_size_study/matching_geometry.py')]=sha(ROOT/'modular_bytetrack/lost_size_study/matching_geometry.py');sources[str(ROOT/'modular_bytetrack/lost_size_study/size_tracker.py')]=sha(ROOT/'modular_bytetrack/lost_size_study/size_tracker.py');sources[str(ROOT/'recovery_failure_audit_v43/labels.py')]=sha(ROOT/'recovery_failure_audit_v43/labels.py')
 p=dict(task='Frozen V31/K4 all-frame GT gate audit; descriptive, no training or gate changes',date='2026-12-08',models=b['models'],inputs=inputs,sources=sources,tracker='Learned V31; max_low_gap=4; all other Config values unchanged',GT_usage='Only offline ownership, diagnostic alignment and labels; never passed to Tracker or scorer',GT_frames='Full original GT files; local frame f maps to first_original_frame+f-1',coverage='Post-NMS cached score>=0.10 boxes at IoU>=0.50; not raw detector recall',source_rule='From prior observations only: first consecutive pair of unique conservative owners anchors original GT; choose latest observed anchored source; ties unknown. Last two owners and high/gallery owner must still match. No future or current GT used to alter tracking.',ownership='Reuse conservative V43 unique marked pedestrian IoU>=0.5 owner; reject ignored overlaps and mixed crops; operational geometric identity proxy, not semantic identity proof',alignment='Offline max-cardinality one-to-one IoU>=0.5 GT/output alignment with IoU tiebreak; not TrackEval/CLEAR metrics',denominators='All valid marked pedestrian GT observations; gate-rate subset requires unique clean prior source, clean cached target, retained/confirmed source and score/gap eligibility before competition. Three seeds are repeated runs, not three times as many independent scenes.',gap='missing=current_local_frame-last_seen-1; frames and seconds recorded; not proven physical occlusion',classification='Chronological descriptive hierarchy, not unique causal attribution. Gate potential is measured before stage competition; actual available edges also logged.',controls='Full GT-free baseline replay vs non-mutating observer replay byte-exact numeric output; archived observations exact on 04/05/11 and archived numeric outputs exact on09/13; source/cache/model hashes locked',no_intervention=True,training=False,independent_test=False)
 path=OUT/'plan.json'
 if path.exists():assert json.loads(path.read_text())==p,'Existing audit plan differs'
 else:save(path,p);save(OUT/'plan_lock.json',dict(sha256=sha(path)))
 return verify()
def verify():
 p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256']
 for f,h in p['sources'].items():assert sha(f)==h,('Source changed',f)
 for e in p['models']:assert sha(e['path'])==e['sha256']
 for e in p['inputs']:
  for key,hkey in [('cache','cache_sha256'),('features','features_sha256'),('GT','GT_sha256')]:assert sha(e[key])==e[hkey],(e['sequence'],key)
 return p
