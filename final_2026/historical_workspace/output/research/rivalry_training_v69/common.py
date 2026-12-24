from pathlib import Path
import sys,os,json,csv,hashlib,importlib.util
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';V66=ROOT/'epoch4_adaptive_fusion_v66';OUT.mkdir(exist_ok=True)
for rel in ['modular_bytetrack/ambiguity_recovery','modular_bytetrack/lost_size_study','modular_bytetrack','shared_yolov8_motion/rollout_data_v31','selective_gap_gate_v48','epoch4_hard_relink_v65','epoch4_adaptive_fusion_v66']:sys.path.insert(0,str(ROOT/rel))
sys.path.insert(0,str(HERE))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def write(p,rows):
 if not rows:return
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def freeze():
 old=json.loads((V66/'results/plan.json').read_text());inv=json.loads((V66/'results/inventory.json').read_text())
 p=dict(date='2026-12-14',task='Training-scene rivalry + ambiguous crop examples, frozen original IoU deployment. No V67 training/selection/evaluation.',seeds=old['seeds'],full_inputs=old['full_inputs'],cached_E4=old['cached_E4'],train_boundaries=old['train_boundaries'],inputs=old['inputs'],rank_models=old['rank_models'],detectors=old['detectors'],base_data=old['base_data'],V66_training=[e for e in inv if e['phase']=='train'],legacy_selection=[e for e in inv if e['phase']=='selection'],start_models=[dict(seed=s,path=str(V66/'results/models/adaptive'/f's{s}'/'best.pt'),sha256=sha(V66/'results/models/adaptive'/f's{s}'/'best.pt')) for s in old['seeds']],
  train_scenes=['MOT17-04-FRCNN','MOT17-05-FRCNN','MOT17-11-FRCNN'],comparison_scenes=['MOT17-09-FRCNN','MOT17-13-FRCNN'],excluded_scenes=['dancetrack0008','dancetrack0012','dancetrack0015'],
  collection='Frozen V31 and frozen V66 ORIGINAL IoU/K4 rollouts in04/05/11. Save whole stages with competing tracks/shared boxes or multiple box candidates. Offline conservative recent2+gallery or historical2high+gallery anchors; ambiguous GT owners remain unknown. Train firsthalf, selection secondhalf. Full group dedup and both-phase cap per(scene,generator,stage,rival-vs-ambiguous-kind,5frameblock); keep whole group, not independently sampled edges.',
  training=dict(epochs=16,lr=.0001,weight_decay=.0001,batch=128,new_row_weight=.5,column_weight=.25,ambiguous_weight=.1,ambiguous_delta_limit=.25,anchor_penalty=.01,new_groups_per_batch=4,gradient_clip=5),
  arms=['row_control','rival_ambiguous'],architecture='Continue V66 adaptive 596trainable residual parameters from preselected seed checkpoint. Frozen V31 anchor/scalers/detector/OSNet/KF/gates. No new parameters. Each epoch covers all legacy+V66training rows once; new groups use a rotating deterministic shuffled stream, four per legacy batch (not all groups guaranteed each epoch). Both trained arms use identical data/order/steps; rival_ambiguous adds column listwise CE + bounded-delta ambiguous regularization.',
  losses='Legacy rowCE + .5 newgroup maskedrowCE + .01 knownpair delta². Candidate additionally .25 columnCE + .1 relu(abs(delta)-.25)² on ambiguous edges. Column targets use known anchor GT, known target owner; multi-positive sameGT tracks share numerator. Unknown source/target labels never negative. Row no-match only allallowed targets known and absent sourceGT. Column no-match only allallowed sources known. Hungarian stays nondifferentiable at runtime; columnCE is a surrogate, not end-to-end assignment training.',
  selection='Common fixed objective for both arms: .4 legacy scene-macroCEall + .3 newgroup scene-macroCErows + .3 scene-macroCErivalcolumns. Include epoch0 and run all16epochs. Select by this objective only; require train+selection rival columns. No09/13metrics or V67 used for choice. Same GT identities may straddle temporal split; development validation, not identity-disjoint.',
  evaluation='Four methods ×3seeds on existing09/13E4development windows: E4baseline,V66frozen,row_control,rival_ambiguous. All original IoU/K4, same cache. All seeds/scenes reported. Not new independent evidence. No V67 rerun in this experiment.',
  acceptance='Report paired deltas against both E4 and V66. Joint goal meanFNlower and everyseed FN/IDSWnotworse; fullquality adds everyseed IDF1/HOTAnotworse. Do not select new candidate by development tracking metrics.',
  source_hashes={str(ROOT/f):sha(ROOT/f) for f in ['selective_gap_gate_v48/tracker.py','shared_yolov8_motion/rollout_data_v31/features.py','shared_yolov8_motion/rollout_data_v31/network.py','epoch4_hard_relink_v65/mining.py','epoch4_adaptive_fusion_v66/fusion.py','modular_bytetrack/assignment.py','modular_bytetrack/kalman.py']},code={f.name:sha(f) for f in HERE.glob('*.py') if f.name not in ['report.py','verify.py','run.py']})
 assert {e['sequence'] for e in p['full_inputs']}==set(p['train_scenes']);assert {e['sequence'] for e in p['inputs']}==set(p['comparison_scenes']);assert all('dancetrack' not in str(e).lower() for e in p['base_data']+p['V66_training']+p['legacy_selection']+p['inputs']+p['full_inputs'])
 path=OUT/'plan.json'
 if path.exists():assert json.loads(path.read_text())==p
 else:save(path,p);save(OUT/'freeze_lock.json',dict(plan_sha256=sha(path),frozen_before_collection_and_training=True))
 return p
def verify():
 p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'freeze_lock.json').read_text())['plan_sha256']
 for f,h in p['code'].items():assert sha(HERE/f)==h
 for f,h in p['source_hashes'].items():assert sha(f)==h
 for r in p['start_models']+p['rank_models']+p['base_data']+p['V66_training']+p['legacy_selection']:assert sha(r['path'])==r['sha256']
 return p
