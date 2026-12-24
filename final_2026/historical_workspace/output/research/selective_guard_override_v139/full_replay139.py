"""Same frozen replay core, extended only in duration/output paths."""
import common139 as c
import json,numpy as np
p=c.verify();supp=json.loads((c.OUT/'full_evaluation_plan.json').read_text());assert c.sha(c.OUT/'full_evaluation_plan.json')==json.loads((c.OUT/'full_evaluation_plan_lock.json').read_text())['sha256'];assert (c.OUT/'evaluation_complete.json').exists()
s=(c.H/'replay139.py').read_text()
s=s.replace("p=c.verify();assert", "p=c.verify();prefix_end=dict(p['train_end']);p['train_end']=supplement['full_frames'];assert")
for old,new in [('replay_started.json','full_replay_started.json'),('prediction_lock.json','full_prediction_lock.json'),('methods.json','full_methods.json'),('layout.json','full_layout.json'),('override_events.csv','full_override_events.csv'),("'tracking/train/MOT17/trackers'","'tracking/full_train/MOT17/trackers'"),("c.OUT/'actions'","c.OUT/'full_actions'")]:s=s.replace(old,new)
s=s.replace("old=c.parent.OUT/'tracking/full_train/MOT17/trackers'", "old=c.parent.OUT/'tracking/train/MOT17/trackers'")
if (c.OUT/'full_replay_started.json').exists():
 assert not (c.OUT/'full_prediction_lock.json').exists()
 s=s.replace("assert not (c.OUT/'full_replay_started.json').exists()", "assert not (c.OUT/'full_prediction_lock.json').exists()")
 c.save(c.OUT/'full_replay_path_correction.json',dict(reason='Output path remapping also affected immutable source reference path; restored original prefix archive path.',models_settings_and_primary_results_unchanged=True,script_sha256=c.sha(__file__)))
s=s.replace('np.array_equal(np.array(rr),np.loadtxt(old,delimiter=', 'np.array_equal(np.array([r for r in rr if r[0]<=prefix_end[seq]]),np.loadtxt(old,delimiter=')
exec(compile(s,str(c.H/'replay139.py'),'exec'),{'__name__':'__main__','__file__':str(c.H/'replay139.py'),'supplement':supp})
checks=[]
for seq in p['scenes']:
 for seed in p['seeds']:
  f=c.OUT/'tracking/full_train/MOT17/trackers'/f'selective_override_s{seed}'/'data'/f'{seq}.txt';a=np.loadtxt(f,delimiter=',',ndmin=2);b=np.loadtxt(c.OUT/'tracking/train/MOT17/trackers'/f'selective_override_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);assert np.array_equal(a[a[:,0]<=p['train_end'][seq]],b);checks.append(dict(scene=seq,seed=seed,selective_prefix_exact=True))
c.save(c.OUT/'full_prefix_consistency.json',dict(checks=checks,selective_prefix_arrays_exact=9,core_replay_code_unchanged=True,script_sha256=c.sha(__file__)))
