import common as c
import sys,json,subprocess,time
p=c.verify();assert c.sha(c.OUT/'models_frozen.json')==json.loads((c.OUT/'model_lock.json').read_text())['sha256'];entries=[]
for arm in ['IoU','Appearance','V31']:
 for seed in (p['seeds'] if arm=='V31' else [None]):
  variant='g04_'+arm+(f'_s{seed}' if seed else '');source=c.V37/'results/tracking/validation/MOT17/trackers'/variant;dest=c.OUT/'tracking/validation/MOT17/trackers'/variant;dest.parent.mkdir(parents=True,exist_ok=True)
  if not dest.exists():dest.symlink_to(source,target_is_directory=True)
  entries.append(dict(variant=variant,role='reference',arm=arm,seed=seed))
for e in json.loads((c.OUT/'models_frozen.json').read_text()):entries.append(dict(variant=f'{e["role"]}_{e["arm"]}_s{e["seed"]}',role=e['role'],arm=e['arm'],seed=e['seed']))
c.save(c.OUT/'tracking_entries.json',entries);jobs=[]
for seed in p['seeds']:
 h=(c.HERE/f'track_{seed}.log').open('w');proc=subprocess.Popen([sys.executable,str(c.HERE/'track.py'),'--seed',str(seed)],stdout=h,stderr=subprocess.STDOUT);jobs.append((proc,h))
try:
 while any(proc.poll() is None for proc,h in jobs):
  if any(proc.poll() not in [None,0] for proc,h in jobs):raise RuntimeError('Tracking error')
  time.sleep(1)
 assert all(proc.returncode==0 for proc,h in jobs)
finally:
 for proc,h in jobs:
  if proc.poll() is None:proc.terminate()
  h.close()
with (c.HERE/'evaluate.log').open('w') as h:subprocess.run(['/opt/homebrew/Caskroom/miniforge/base/bin/python',str(c.HERE/'evaluate.py')],stdout=h,stderr=subprocess.STDOUT,check=True)
print('TRACKING_AND_EVALUATION_DONE',flush=True)
