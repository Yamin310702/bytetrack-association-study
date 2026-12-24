from pathlib import Path
import sys,json,datetime,hashlib,csv,importlib.util
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results'
sys.path.insert(0,str(ROOT/'official_frozen_comparison_v97'))
import common97 as parent
save=parent.save;write=parent.write;sha=parent.sha;module=parent.module
SEEDS=[20261201,20261202,20261203]
def freeze():
 if (OUT/'plan.json').exists():return verify()
 p=parent.verify();v=parent.parent.verify();files=[]
 for r in json.loads((parent.OUT/'forward_complete.json').read_text())['completed']:
  files.extend(r['files'])
 deps=[ROOT/x for x in ['appearance_memory_v84/tracker84.py','shared_feature_joint_v82/infer82.py','shared_feature_joint_v82/model82.py','frozen_validation_v96/features96.py','frozen_validation_v96/decoder96.py','learned_relink_v95/model95.py','modular_bytetrack/assignment.py','recovery_failure_audit_v43/labels.py']]
 d=dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),scenes=p['selected'],excluded=['dancetrack0016','dancetrack0020'],parent_plan_sha256=sha(parent.OUT/'plan.json'),same_detection_cache=p['cache'],archives=files,data_root=p['data_root'],checkpoint=v['checkpoint'],rank_checkpoint=v['rank_checkpoint'],models=v['models'],official=p['official'],primary_V95_seed=20261203,seed_policy='Report all three previously trained seeds; seed3 primary because fixed in V108-V112 comparisons, not selected from this outcome.',settings=v['settings'],official_settings=p['settings'],protocol='No training or tuning. Live full2649frame replay. Every prediction must match V97 archives exactly. Same fresh YOLO detections and OSNet vectors checked bytewise against V96. All model weights/buffers unchanged. All GT offline after locked forward.',runtime='CPU1thread, deterministic float32, all sequences full warmup histories. First10frames each scene excluded from timing summary, all raw frame timings retained. Measure common imageprep+YOLO separately, OSNet only charged to own arms; motion and tracker timed separately. V95 extra includes pre-snapshot, stream query, decoder and stream-step. Shared V82 state is exact because V95 alters output IDs only. Alternate official versus own call order by frame parity. Wall component sum is an estimate, not separately sustained pipeline FPS. Audit hooks, export, deep-size snapshots and GT excluded. Official timing instance uninstrumented; separate traced duplicate verified identical each frame.',position='Pre-association/prediction centres, not post-detection output boxes. Last2 source detections must agree under conservative offline GT owner, current validGT present. Report conditional and unique(scene,GT,frame,missinggap) shared cohorts, gaps0/1/2-4/5-10/>10; missing observation gap is not measured occlusion. V95 coordinates exactlyV82 by design; no separate predictor improvement claimed.',memory='Recursive retained Python object+NumPy/tensor storage bytes at frame1,every100,last; unique object/storage pointers deduplicated; excludes model parameters, module globals, audit/timing/export logs, whole-sequence cache and allocator workspace. Report model tensor storage separately. Not RSS/peak GPU memory. Include V82 unbounded histories/gallery and V95 stream/alias growth; pinned official removed list also retained. No memory pruning changes.',dependencies={str(f):sha(f) for f in deps},codes={f.name:sha(f) for f in H.glob('*.py') if f.name in ['common113.py','replay113.py','audit113.py']},checkpoints={str(f):sha(f) for f in [Path(v['checkpoint']),Path(v['rank_checkpoint'])]+[Path(x['path']) for x in v['models']]},comparison_scope='Already reused development0023/0024/0027, not independent test or original-paper benchmark. Official tracker uses the same custom YOLO checkpoint, not original YOLOX weights. Different lifecycle, association and output geometry mean this is whole-tracker comparison, not isolated neural-vs-KF causal test.')
 save(OUT/'plan.json',d);save(OUT/'freeze_lock.json',dict(sha256=sha(OUT/'plan.json'),before_live_replay=True));return d

def verify():
 p=json.loads((OUT/'plan.json').read_text());parent.verify();assert sha(OUT/'plan.json')==json.loads((OUT/'freeze_lock.json').read_text())['sha256'];assert sha(parent.OUT/'plan.json')==p['parent_plan_sha256']
 for r in p['same_detection_cache']+p['archives']:assert sha(r['path'])==r['sha256']
 for f,v in p['dependencies'].items():assert sha(f)==v
 for f,v in p['checkpoints'].items():assert sha(f)==v
 for f,v in p['codes'].items():assert sha(H/f)==v
 assert not set(p['scenes'])&set(p['excluded']);return p
