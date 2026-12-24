from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results';sys.path.insert(0,str(ROOT/'prior_rivalry_v99'));import common99 as old
V95=old.V95;V96=old.V96;save=old.save;write=old.write;sha=old.sha;module=old.module;SEEDS=old.SEEDS
# Compatibility aliases used by the fixed V99 trainer/rollout, without changing the parent experiment.
a=old.a

def inputs():return V95.inputs()
def load_scene(seq,N):
 import gzip,pickle,numpy as np
 frames={};stages={};path=OUT/'mining_traces'/f'{seq}.pkl.gz'
 with gzip.open(path,'rb') as h:
  while True:
   try:r=pickle.load(h)
   except EOFError:break
   if r['frame']>N:continue
   frames[r['frame']]=r['baseline_frame'];stages[r['frame']]=r.get('baseline_high')
 with np.load(next(r for r in V95.verify()['cache'] if r['scene']==seq)['path']) as z:off=z['offsets'][:N+1].copy();n=int(off[-1]);d=z['boxes'][:n].copy();v=z['reid'][:n].copy()
 return frames,stages,off,d,v

def freeze():
 if (OUT/'data_plan.json').exists():return verify()
 old.verify();p=old.verify();items=inputs();N={i['sequence']:i['info']['validation_frames'] for i in items};lock=json.loads((old.OUT/'models_lock.json').read_text());miners=[dict(seed=r['seed'],**r['full']) for r in lock['models']];d={k:p[k] for k in ['checkpoint','rank_checkpoint','v95_models','excluded','seeds','architecture','loss','selection','evaluation']};d.update(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),scenes=list(N),train_end=N,training_unique_frames=sum(N.values()),parent_plan_sha256=sha(old.OUT/'data_plan.json'),old_data_sha256=sha(old.OUT/'examples.pkl'),miners=miners,training_GT_root=str(Path(items[0]['GT']).parents[2]),collection='Full MOT17-04/05/11 promoted to training:1050+837+900=2787frames. Previously used internal/validation tails are now TRAIN,never new validation. Four real causal mining trajectories:V82 and3frozen V99fullmodels. Exact current cached YOLO/OSNet,freshP3perframe,own motion per miner;no synthetic boxes/dropouts/swaps. GT only after all mining predictions locked. Same conservative2highmemory+nativeanchor labels as V99;unknowns remainunknown. Preserve all old V99examples;retain allnewknown-negative rows and columnrivals;newpurepositive rows capped1per(scene,sourceGT,stage,5frameblock) acrossminers. Dedup exact causal features/labels/protection with provenance;repeated policies do not create new independent frames.',training='Same546param bounded residual,loss,lr.001,20epoch3sceneOOF×3seeds as V99. Change data only. Fit norm onlyfittraining scenes. Epoch from pooled OOF loss;fullrefit;strict closed-loop train safety controlsON/OFF before external. No epoch/threshold/bound/seed choice from DanceTrack.',code={f.name:sha(f) for f in H.glob('*.py') if f.name in ['common100.py','mine100.py','collect100.py']});save(OUT/'data_plan.json',d);save(OUT/'data_lock.json',dict(sha256=sha(OUT/'data_plan.json')));return d

def verify():
 old.verify();p=json.loads((OUT/'data_plan.json').read_text());assert sha(OUT/'data_plan.json')==json.loads((OUT/'data_lock.json').read_text())['sha256'];assert sha(old.OUT/'data_plan.json')==p['parent_plan_sha256'];assert sha(old.OUT/'examples.pkl')==p['old_data_sha256']
 for m in p['miners']:assert sha(m['path'])==m['sha256']
 for f,h in p['code'].items():assert sha(H/f)==h
 return p
