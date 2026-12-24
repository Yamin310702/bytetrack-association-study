import common as c
import json,sys,subprocess,time
plan=c.verify();f=c.OUT/'models_frozen.json';assert c.sha(f)==json.loads((c.OUT/'models_lock.json').read_text())['sha256'];entries=[]
for gap in [1,4]:
 for arm in ['IoU','Appearance','V31']:
  for seed in ([20261201,20261202,20261203] if arm=='V31' else [None]):
   variant=f'g{gap:02}_{arm}'+(f'_s{seed}' if seed else '');source=c.V37/'results/tracking/validation/MOT17/trackers'/variant;target=c.OUT/'tracking/validation/MOT17/trackers'/variant;target.parent.mkdir(parents=True,exist_ok=True);assert source.exists()
   if not target.exists():target.symlink_to(source,target_is_directory=True)
   entries.append(dict(variant=variant,gap=gap,arm=arm,seed=seed))
 for arm in plan['arms']:
  for seed in plan['seeds']:entries.append(dict(variant=f'g{gap:02}_{arm}_s{seed}',gap=gap,arm=arm,seed=seed))
c.save(c.OUT/'tracking_entries.json',entries);jobs=[]
for seed in plan['seeds']:
 log=(c.HERE/f'track_s{seed}.log').open('a');p=subprocess.Popen([sys.executable,str(c.HERE/'track_new.py'),'--seed',str(seed)],stdout=log,stderr=subprocess.STDOUT);jobs.append((p,log))
try:
 while any(p.poll() is None for p,_ in jobs):
  if any(p.poll() not in [None,0] for p,_ in jobs):raise RuntimeError('Tracking failed;inspect logs')
  time.sleep(1)
 assert all(p.returncode==0 for p,_ in jobs)
finally:
 for p,log in jobs:
  if p.poll() is None:p.terminate()
  log.close()
c.save(c.OUT/'tracking_complete.json',dict(methods=len(entries),natural_frames_each=636,models_frozen_before_tracking=True));print('ALL22 TRACKING METHODS COMPLETE',flush=True)
