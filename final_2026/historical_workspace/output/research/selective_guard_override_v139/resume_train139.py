"""Resume after NumPy-integer JSON metadata serialization, without retraining saved folds."""
import common139 as c
import json,csv,pickle,time,collections
import numpy as np,torch
from model139 import load
def native(v):
 if isinstance(v,np.generic):return v.item()
 if isinstance(v,dict):return {k:native(x) for k,x in v.items()}
 if isinstance(v,(list,tuple)):return [native(x) for x in v]
 return v
p=c.verify();assert (c.OUT/'training_started.json').exists();assert not (c.OUT/'training_complete.json').exists();original_save=c.save
c.save=lambda path,value:original_save(path,native(value))
lock=json.loads((c.OUT/'data_lock.json').read_text());history=list(csv.DictReader(open(c.OUT/'training_history.csv')));completed=[]
for f in lock['files']:
 path=c.OUT/'models'/f's{f["seed"]}'/f'{f["held_scene"]}.pt'
 if not path.exists():continue
 m,d=load(path);assert d['updates']==200 and d['training_data_sha256']==f['sha256'];rows=pickle.load(open(f['path'],'rb'));h=[r for r in history if int(r['seed'])==f['seed'] and r['held_scene']==f['held_scene']];assert len(h)==200 and sorted(int(r['update']) for r in h)==list(range(1,201))
 with torch.no_grad():prob=m(torch.tensor(np.array([r['features'] for r in rows],np.float32))).sigmoid().numpy()
 blocked=[r for r in rows if r['A0']<=0 and r['label']>=0];conditional={r['label'] for r in blocked}=={0,1};scope=np.array([r['actual_scope'] for r in rows]);completed.append(dict(seed=f['seed'],held_scene=f['held_scene'],fit_scenes=f['fit_scenes'],whole_held_video_excluded=True,trained=True,updates=200,parameters=1185,conditional_blocked_loss_available=conditional,fit_actual_scope_edges=int(scope.sum()),fit_actual_scope_safe=sum(r['label']==1 and r['actual_scope'] for r in rows),fit_actual_scope_unsafe=sum(r['label']==0 and r['actual_scope'] for r in rows),fit_actual_scope_unknown=sum(r['label']==-1 and r['actual_scope'] for r in rows),fit_permissions=int(((prob>=.90)&scope).sum()),fit_safe_permissions=int(sum(prob[i]>=.90 and r['actual_scope'] and r['label']==1 for i,r in enumerate(rows))),fit_unsafe_permissions=int(sum(prob[i]>=.90 and r['actual_scope'] and r['label']==0 for i,r in enumerate(rows))),maximum_gradient_norm=max(float(r['gradient_norm']) for r in h),model=str(path),sha256=c.sha(path)))
assert completed
c.save(c.OUT/'training_serialization_recovery.json',dict(reason='NumPy int64 fit-permission metadata was not JSON-native; saved completed checkpoint and200-update history preserved.',completed_models_reused=completed,script_sha256=c.sha(__file__),objective_threshold_and_update_budget_unchanged=True))
s=(c.H/'train139.py').read_text();s=s.replace("assert not (c.OUT/'training_started.json').exists();", "assert (c.OUT/'training_started.json').exists();")
s=s.replace('hist=[];checks=[];clock=time.perf_counter()', 'hist=resume_history;checks=resume_completed;clock=time.perf_counter()')
s=s.replace("for f in lock['files']:\n  seed=", "for f in lock['files']:\n  if any(r['seed']==f['seed'] and r['held_scene']==f['held_scene'] for r in resume_completed):continue\n  seed=")
exec(compile(s,str(c.H/'train139.py'),'exec'),{'__name__':'__main__','__file__':str(c.H/'train139.py'),'resume_history':history,'resume_completed':completed})
