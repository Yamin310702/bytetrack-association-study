from pathlib import Path
import os,sys,json,csv,hashlib,importlib.util
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';V50=ROOT/'hard_fusion_v50';V48=ROOT/'selective_gap_gate_v48'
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
 base=json.loads((V50/'results/plan.json').read_text());inputs=[e for e in base['inputs'] if e['phase']=='validation'];phase='validation_development_half';methods=[]
 for seed in base['seeds']:
  for name,root,variant,model,mode in [('original',V50,f'original_s{seed}',ROOT/'shared_yolov8_motion/rollout_data_v31/results/models'/f's{seed}'/'best.pt','baseline'),('expanded_V31',V48,f'motion_appearance_s{seed}',ROOT/'shared_yolov8_motion/rollout_data_v31/results/models'/f's{seed}'/'best.pt','motion_appearance'),('hard_replay',V50,f'hard_replay_s{seed}',V50/'results/models/hard_replay'/f's{seed}'/'best.pt','motion_appearance')]:
   matches=root/'results/tracking'/phase/'CLEAR_matches.csv';metrics=root/'results/tracking'/phase/'metrics.csv';predictions={e['sequence']:str(root/'results/tracking'/phase/'MOT17/trackers'/variant/'data'/f'{e["sequence"]}.txt') for e in inputs};methods.append(dict(name=name,seed=seed,variant=variant,model=str(model),model_sha256=sha(model),gate_mode=mode,matches=str(matches),matches_sha256=sha(matches),metrics=str(metrics),metrics_sha256=sha(metrics),predictions=predictions,prediction_sha256={s:sha(f) for s,f in predictions.items()}))
 p=dict(task='Non-mutating descriptive audit of remaining CLEAR IDSW transitions; no training/intervention',date='2026-12-11',inputs=inputs,methods=methods,fixed_sources={**base['code'],**base['fixed_sources']},code={str(HERE/f):sha(HERE/f) for f in ['common.py','logic.py','audit.py']},GT_usage='Offline diagnostic labels only; never in scorer/assignment. GT owner is conservative unique-IoU geometric proxy.',event_rule='Reconstruct previous CLEAR match for each GT and assert all archived IDSW flags. Diagnose switch frame and first annotated owner-proxy break in interval after previous match. Primary categories are hierarchical descriptions, not unique causal proof.',counterfactual='On V50 actual candidate features, compute seed-matched V31 rewards offline. Positive V31 reward is diagnostic, not a replayed match or proof of improvement.',controls='Observer replay numeric outputs byte-exact archived outputs for all18 scene/method/seed runs; model tensors unchanged; copied KF prediction nonmutating.',training=False,independent_test=False)
 path=OUT/'plan.json'
 if path.exists():assert json.loads(path.read_text())==p,'Audit plan changed'
 else:save(path,p)
 for f,h in p['fixed_sources'].items():assert sha(f)==h
 for m in methods:
  for k in ['model','matches','metrics']:assert sha(m[k])==m[k+'_sha256']
  for s,f in m['predictions'].items():assert sha(f)==m['prediction_sha256'][s]
 for e in inputs:
  for k,h in [('cache','cache_sha256'),('features','features_sha256'),('GT','GT_sha256')]:assert sha(e[k])==e[h]
 return p
