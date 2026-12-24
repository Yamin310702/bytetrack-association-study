from pathlib import Path
import sys,os,json,csv,hashlib,importlib.util
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';OUT.mkdir(exist_ok=True);V71=ROOT/'rejection_preservation_v71'
for rel in ['modular_bytetrack/ambiguity_recovery','modular_bytetrack/lost_size_study','modular_bytetrack','shared_yolov8_motion/rollout_data_v31','selective_gap_gate_v48','epoch4_adaptive_fusion_v66']:sys.path.insert(0,str(ROOT/rel))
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
 old=json.loads((V71/'results/plan.json').read_text());p={k:old[k] for k in ['seeds','full_inputs','cached_E4','train_boundaries','inputs','train_scenes','comparison_scenes','excluded_scenes','source_hashes']}
 p.update(parent=dict(path=str(ROOT/'learned_safe_recovery_v73/results'),examples_sha256=sha(ROOT/'learned_safe_recovery_v73/results/examples.pkl'),validation_labels_sha256={str(s):sha(ROOT/'learned_safe_recovery_v73/results'/f'labels_s{s}.json') for s in old['seeds']}),task='One predeclared training-only positive-enrichment pass after V73 safe-label scarcity; architecture/thresholds/validation unchanged.',models=[dict(seed=s,path=str(V71/'results/models/preserve_rejection'/f's{s}'/'best.pt'),sha256=sha(V71/'results/models/preserve_rejection'/f's{s}'/'best.pt')) for s in p['seeds']],
  proposal=dict(confirmed_gap_max=15,min_predicted_IoU=.20,tentative_min_IoU=.30,min_EMA_cosine=.60,min_last_high_cosine=.55,size_min=.5,size_max=2.,max_existing_output_IoU=.70,max_actions_per_frame=1),
  collection='Retain all original540examples and EXACT180validation labels. Extra mining TRAIN prefixes only: GT-free proposals then offline require clean same-person source/target, current nativeFN, compatible/no past-nativeID. Exclude original selected hashes. Deterministic hash +one per(scene,GT,sourcekind,10frameblock),max60extra/scene before counterfactual outcomes. New labels stop at train boundary. No extra validation collection or threshold changes. This is training-only GT-guided enrichment,not a fresh validation experiment.',
  labels='Safe1 iff source/target clean sameGT, no past-native-ID conflict, currentFN target recovered, whole-PHASE FNlower, no GTmoreIDSW, IDF1notlower, FP/Fragnotmore; HOTA is reserved for final comparison. Safe0 iff known identity-risk or metrics harmful, or known sameGT case fails full goal. Otherwise -1. Identity-risk1 iff known source-targetdifferent or targetGT previous nativeIDdifferent fromsource;0 iff knownsame with compatible/no prior ID;unknown -1. All labels OFFLINE only.',
  training=dict(epochs=60,lr=.001,weight_decay=.0001,batch=64,risk_loss_weight=.5),
  architecture='30 past/current-only features →32ReLU→16ReLU→2logits (safe,identity-risk);1554 parameters. Feature scaler fit labelled training rows only. Frozen V71 original association/KF/detector/OSNet. Zero final weights+bias[-4,0] gives reject-all epoch0.',
  inference='GT-free proposals only. Safe sigmoid>=.80 AND risk sigmoid<=.20; take maximum(safe_logit-risk_logit),max1pair/frame. Same checkpoint safe-only ablation ignores risk threshold. No GT lookup, raw IDs, future frames, native identity IDs or GT labels in model features.',
  selection='60epochs, use only04/05/11suffix labels:balanced safeBCE+.5balancedriskBCE. Eligible trained checkpoint accepts>=1knownsafe, accepts0knownunsafe and0knownidentityrisk at fixed.80/.20. Minimum objective among eligible; if none choose explicit reject-all epoch0. No09/13orV67selection.',
  evaluation='V71 baseline vs safe-only vs anti-handoff on09/13 reuseddevelopment windows,3seeds. Original caches fixed, all outcomes reported. Not independent test.',
  source_files={str(ROOT/f):sha(ROOT/f) for f in ['selective_gap_gate_v48/tracker.py','shared_yolov8_motion/rollout_data_v31/features.py','modular_bytetrack/assignment.py','modular_bytetrack/kalman.py','epoch4_adaptive_fusion_v66/fusion.py']},code={f.name:sha(f) for f in HERE.glob('*.py') if f.name not in ['run.py','report.py','verify.py']})
 assert all('dancetrack' not in str(e).lower() for e in p['inputs']+p['full_inputs']);path=OUT/'plan.json'
 if path.exists():assert json.loads(path.read_text())==p
 else:save(path,p);save(OUT/'freeze_lock.json',dict(sha256=sha(path),before_collection_labels_training=True))
 return p
def verify():
 p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'freeze_lock.json').read_text())['sha256']
 for f,h in p['code'].items():assert sha(HERE/f)==h
 for f,h in p['source_files'].items():assert sha(f)==h
 for r in p['models']:assert sha(r['path'])==r['sha256']
 parent=Path(p['parent']['path']);assert sha(parent/'examples.pkl')==p['parent']['examples_sha256']
 for seed,h in p['parent']['validation_labels_sha256'].items():assert sha(parent/f'labels_s{seed}.json')==h
 return p
