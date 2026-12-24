import common as c
import json,sys,time,subprocess
p=c.verify();jobs=[]
for seed in p['seeds']:
 h=(c.HERE/f'train_{seed}.log').open('w');proc=subprocess.Popen([sys.executable,str(c.HERE/'train.py'),'--seed',str(seed)],stdout=h,stderr=subprocess.STDOUT);jobs.append((proc,h))
try:
 while any(proc.poll() is None for proc,h in jobs):
  if any(proc.poll() not in [None,0] for proc,h in jobs):raise RuntimeError('Training worker failed')
  time.sleep(1)
 assert all(proc.returncode==0 for proc,h in jobs)
finally:
 for proc,h in jobs:
  if proc.poll() is None:proc.terminate()
  h.close()
entries=[]
for arm in p['arms']:
 for seed in p['seeds']:
  for role,file in [('selected','best.pt'),('final_diagnostic','final.pt')]:
   f=c.OUT/'models'/arm/f's{seed}'/file;entries.append(dict(arm=arm,seed=seed,role=role,path=str(f),sha256=c.sha(f)))
c.save(c.OUT/'models_frozen.json',entries);c.save(c.OUT/'model_lock.json',dict(sha256=c.sha(c.OUT/'models_frozen.json'),all12_frozen_before_tracking=True));print('ALL6TRAININGS_AND12CHECKPOINTS_FROZEN',flush=True)
