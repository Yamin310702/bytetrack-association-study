from pathlib import Path
import sys,json,hashlib,csv,importlib.util,os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results';V56=ROOT/'research_solution_v56'
sys.path.insert(0,str(V56))
spec=importlib.util.spec_from_file_location('v56_common',V56/'common.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def write(p,rows):
 if not rows:return
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def module(name,path):return old.module(name,path)
def prepare():
 base=old.prepare();sources=[]
 for e in base['inputs']:
  if e['phase']!='train':continue
  d=dict(e);d['cache']=e['prefix_cache'];d['cache_sha256']=e['prefix_cache_sha256'];d['features']=e['prefix_features'];d['features_sha256']=e['prefix_features_sha256'];sources.append(d)
 plan=dict(task='Fine-tune own V31 neural ranker on training-only V31 failure rollouts, preserving all original contexts',date='2026-12-12',seeds=base['seeds'],models=base['models'],base_data=base['restored_data'],selection_data=base['selection_data'],train_inputs=sources,evaluation_inputs=[e for e in base['inputs'] if e['phase']=='validation'],arms=['replay_control','hard_replay'],epochs=20,lr=.0001,weight_decay=.0001,batch=128,max_hard_fraction=.10,max_hard_repeats=4,training='Warm start corresponding V31 seed; all1330parameters trainable; frozen original scaler; uniform CE. Every epoch includes all20192original contexts in both arms. Append min(floor(.1*20192),4*H) extra draws: original contexts in control, verified new hard contexts in hard arm. Same numberupdates and identical original permutation.',selection='Scene-balanced uniform CE on previously inspected later04/05/11selection windows, include epoch0. Neither09/13norDanceTrackusedforcheckpointselection. Closed-looptrackingreportedafterselection; staticCEisnottrackingmetric.',labels='Strict unique marked GT IoU>=.5 owner with mixed-crop exclusion; unknown masked; no-match only when ALL allowed candidates have known owners and none is anchor. Anchor from first consistent observed history pair, gallery must still match. GT only offline labeling after update; no GT decision input.',collection='Only first halves04/05/11 total1393frames,3frozen V31 seeds,originalIoUgates,K4. New rollout contexts,not newimages/identities. Dedup fullfeature/label bytes againstbase and acrossseeds; cap oneper scene/GT/stage/kind/30frameblock.',promotion='Report all seeds and both controls. Do not claim improvement from CE alone; no unseen dataset consumed. No sweep after seeing metrics.',fixed_sources=base['fixed_sources'],code={str(HERE/f):sha(HERE/f) for f in ['common.py','collect.py','train.py','evaluate.py']})
 p=OUT/'plan.json'
 if p.exists():assert json.loads(p.read_text())==plan,'Locked plan changed'
 else:save(p,plan)
 for e in sources:
  for k in ['cache','features','GT']:assert sha(e[k])==e[k+'_sha256']
 return plan
