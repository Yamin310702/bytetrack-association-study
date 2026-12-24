from pathlib import Path
import sys,os,json,csv,hashlib,importlib.util
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';OUT.mkdir(exist_ok=True);V69=ROOT/'rivalry_training_v69';V66=ROOT/'epoch4_adaptive_fusion_v66'
for rel in ['modular_bytetrack/ambiguity_recovery','modular_bytetrack/lost_size_study','modular_bytetrack','shared_yolov8_motion/rollout_data_v31','selective_gap_gate_v48','epoch4_hard_relink_v65','epoch4_adaptive_fusion_v66']:sys.path.insert(0,str(ROOT/rel))
sys.path.insert(0,str(HERE))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def write(p,rr):
 if not rr:return
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for r in rr for k in r)));w.writeheader();w.writerows(rr)
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def freeze():
 old=json.loads((V69/'results/plan.json').read_text());old['source_hashes']=dict(old['source_hashes'],**{str(V69/f):sha(V69/f) for f in ['train.py','losses.py']});lock=json.loads((V69/'results/collection_lock.json').read_text());p={k:old[k] for k in ['seeds','full_inputs','cached_E4','train_boundaries','inputs','rank_models','detectors','base_data','V66_training','legacy_selection','start_models','train_scenes','comparison_scenes','excluded_scenes','source_hashes']}
 p.update(date='2026-12-14',task='Preserve V66 rejection while learning matching; training-scene data only; no V67 data.',V69_models=[dict(seed=s,path=str(V69/'results/models/rival_ambiguous'/f's{s}'/'best.pt'),sha256=sha(V69/'results/models/rival_ambiguous'/f's{s}'/'best.pt')) for s in p['seeds']],old_groups={phase:dict(path=str(V69/'results'/(phase+'_groups.pkl')),sha256=lock[phase]) for phase in ['train','selection']},arms=['continuation_control','preserve_rejection'],
  collection='Frozen V66 and V69 original-IoU/K4 rollouts on04/05/11. Offline store full stage groups containing rows whose V66 maximum allowed reward<=0 (teacher independently rejects all candidates). Conservative source recent2+gallery or historical2high+gallery; known GT positive edges EXEMPT from rejection preservation. Remaining known-negative edges get full weight, unknown edges get0.25 teacher-distillation weight (not GT negatives). Same prefix/suffix boundaries; exact dedup; per(scene,generator,stage,knownnegative-vs-unknown,5frameblock) cap both phases. Never reads V67.',
  training=dict(epochs=16,lr=.0001,weight_decay=.0001,batch=128,oldgroup_row_weight=.5,column_weight=.25,rejectgroup_row_weight=.25,anchor_penalty=.01,rejection_weight=.5,unknown_weight=.25,target_margin=.05,old_groups_per_batch=4,reject_groups_per_batch=4,gradient_clip=5),
  architecture='596 V66 residual parameters continued from preselected V66 checkpoint; V31/scalers/detector/OSNet/KF/gate frozen. Both arms same data/order/steps. Symmetric V69 ambiguity shrinkage removed in BOTH new arms. Candidate alone adds upward-only teacher-rejection hinge squared.',
  loss='Both:legacyCE+.5oldgroupRowCE+.25columnCE+.25rejectgroupRowCE+.01knownpairdelta². Preserve arm adds .5 weighted mean(relu(r_student-min(r_V66,-.05))² on protected edges). Weight1 GT-knownnegative, .25 unknown. GT-knownpositive exempt. Unknowns masked from supervised CE. Teacher is a regularization reference, not ground truth. Frozen precomputed teacher rewards do not backprop.',
  selection='Common both-arms objective=.4legacy scene-macroCE+.2oldgroupRowmacroCE+.2columnmacroCE+.2newrejectgroupKnownRowmacroCE. Eligible iff validation GT-knownnegative protected-edge flips==0 and all protected-edge flip rate<=1%. Flip means studentreward>1e-5 (float tolerance); also report raw >0 flips. Include epoch0; select minimum objective among eligible; run all16epochs. No09/13metric selection. Temporal split identities may overlap.',
  evaluation='Four methods ×3 seeds on reused09/13 development windows only:V66,V69,continuation_control,preserve_rejection. Identical E4 cache/originalIoU/K4. All seeds/scenes reported, no V67 rerun.',
  acceptance='Compared with BOTH V66 and V69: meanFNlower and everyseedFN/IDSWnotworse; fullquality alsoeveryseedIDF1/HOTAnotworse. Validation rejection constraint does not imply runtime zero extra switches.',
  code={f.name:sha(f) for f in HERE.glob('*.py') if f.name not in ['report.py','verify.py','run.py']})
 assert all('dancetrack' not in str(e).lower() for e in p['full_inputs']+p['inputs']+p['base_data']+p['V66_training']+p['legacy_selection']);path=OUT/'plan.json'
 if path.exists():assert json.loads(path.read_text())==p
 else:save(path,p);save(OUT/'freeze_lock.json',dict(plan_sha256=sha(path),before_collection_training=True))
 return p
def verify():
 p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'freeze_lock.json').read_text())['plan_sha256']
 for f,h in p['code'].items():assert sha(HERE/f)==h
 for f,h in p['source_hashes'].items():assert sha(f)==h
 for r in p['start_models']+p['V69_models']+p['rank_models']+p['base_data']+p['V66_training']+p['legacy_selection']+list(p['old_groups'].values()):assert sha(r['path'])==r['sha256']
 return p
