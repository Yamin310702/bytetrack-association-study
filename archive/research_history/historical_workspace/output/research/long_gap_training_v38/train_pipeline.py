import common as c
import json,subprocess,time,sys
plan=c.verify();assert (c.OUT/'training_data_manifest.json').exists() and (c.OUT/'data_lock.json').exists();jobs=[]
for seed in plan['seeds']:
 log=(c.HERE/f'train_s{seed}.log').open('a');p=subprocess.Popen([sys.executable,str(c.HERE/'train.py'),'--seed',str(seed)],stdout=log,stderr=subprocess.STDOUT);jobs.append((p,log))
try:
 while any(p.poll() is None for p,_ in jobs):
  if any(p.poll() not in [None,0] for p,_ in jobs):raise RuntimeError('Training worker failed;inspect seed logs')
  time.sleep(1)
 assert all(p.returncode==0 for p,_ in jobs)
finally:
 for p,log in jobs:
  if p.poll() is None:p.terminate()
  log.close()
entries=[]
for arm in plan['arms']:
 for seed in plan['seeds']:
  p=c.OUT/'models'/arm/f's{seed}'/'best.pt';s=json.loads(p.with_name('summary.json').read_text());assert c.sha(p)==s['checkpoint_sha256'];assert s['updates']==2880;entries.append(dict(arm=arm,seed=seed,path=str(p),sha256=c.sha(p),best_epoch=s['best_epoch'],selected_weights_changed=s['selected_weights_changed']))
c.save(c.OUT/'models_frozen.json',entries);c.save(c.OUT/'models_lock.json',dict(sha256=c.sha(c.OUT/'models_frozen.json'),all6_selected_before_tracking=True));print('ALL6 TRAINED AND CHECKPOINTS FROZEN',entries,flush=True)
