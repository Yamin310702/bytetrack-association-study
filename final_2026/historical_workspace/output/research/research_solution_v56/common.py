from pathlib import Path
import os,sys,json,csv,hashlib,importlib.util
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';V31=ROOT/'shared_yolov8_motion/rollout_data_v31';V49=ROOT/'adaptive_fusion_v49'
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
 inputs=json.loads((ROOT/'hard_fusion_v50/results/plan.json').read_text())['inputs'];old=json.loads((V31/'results/group_inventory.json').read_text());thin=json.loads((V49/'results/inventory.json').read_text());selection=json.loads((ROOT/'retention_selection_v54/results/inventory.json').read_text());full=[dict(path=str(V31/'results'/r['path']),sha256=r['sha256'],phase=r['phase'],scene=r['scene']) for r in old if r['phase']=='train'];small=[r for r in thin if r['phase']=='train'];models=[]
 for seed in [20261201,20261202,20261203]:
  path=V31/'results/models'/f's{seed}'/'best.pt';models.append(dict(seed=seed,path=str(path),sha256=sha(path)))
 p=dict(task='Matched data-restoration ablation plus baseline-preserving bounded association residual',date='2026-12-11',inputs=inputs,models=models,seeds=[20261201,20261202,20261203],arms=['thin_fusion','restored_fusion','bounded_residual'],thin_data=small,restored_data=full,selection_data=selection,epochs=30,epoch_draws=18424,lr=.001,weight_decay=.0001,batch=128,residual_bound=.25,residual_penalty=.01,training='Same uniform listwise CE and30x18424draw budget for all arms; no50/50class reweight. Same seed/frozenV31train-onlyscaler and initialFusion weights across thin/restored data arms. Sample permuted pools in cycles to budget; data pools have different sizes and contexts.',selection='Mean of per-scene uniform CE on later04/05/11development windows,0...30epochs, initialization included; no09/13orDanceTrackmetrics for checkpoint selection.',architecture='thin/restored same596parameter motion/app/gate/no-matchFusion from scratch. residual freezes1330parameter V31 and adds554parameter27→16→1tanh pair-query correction times9→8→1sigmoid query gate; zero-initialized correction output, |delta|<=0.25, sameV31no-match. This preserves original scores exactly at initialization.',inference='Same original IoU gates and K4 scope for all methods. No expanded Mahalanobis gate or temperature/bias changes in this experiment.',data_caveat='RestoredV31useslegacyuniqueGT-IoU ownership, diverse rollouts and1768extra contexts; thinV49usesstrictermixed-cropownerfilter andsinglepolicy. Thus data intervention includes policy/label support, not isolated negative count. Neither label rule is semantic identity proof.',evaluation='Previously inspected09/13MOTwindows andalreadyobservedDanceTrack0001/0002/0006may be used only as development diagnostics,not independentconfirmation. Do not consume untouchedreserve unless chosen candidate shows material development benefit.',code={str(HERE/f):sha(HERE/f) for f in ['common.py','solution_model.py','train.py','infer.py']},fixed_sources={str(V31/'network.py'):sha(V31/'network.py'),str(V31/'features.py'):sha(V31/'features.py'),str(V49/'model.py'):sha(V49/'model.py'),str(ROOT/'selective_gap_gate_v48/tracker.py'):sha(ROOT/'selective_gap_gate_v48/tracker.py')})
 path=OUT/'plan.json'
 if path.exists():assert json.loads(path.read_text())==p,'Locked plan differs'
 else:save(path,p)
 for f,h in p['fixed_sources'].items():assert sha(f)==h
 for r in models+full+small+selection:assert sha(r['path'])==r['sha256']
 for e in inputs:
  for f,k in [('cache','cache_sha256'),('features','features_sha256'),('GT','GT_sha256')]:assert sha(e[f])==e[k]
 return p
