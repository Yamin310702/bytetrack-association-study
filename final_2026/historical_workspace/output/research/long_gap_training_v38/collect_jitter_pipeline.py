import common as c
import subprocess,sys,json,time
p=c.verify();jobs=[]
for r in p['inputs']:
 log=(c.HERE/f'jitter_{r["phase"]}_{r["sequence"]}.log').open('w');proc=subprocess.Popen([sys.executable,str(c.HERE/'collect_jitter.py'),'--phase',r['phase'],'--scene',r['sequence']],stdout=log,stderr=subprocess.STDOUT);jobs.append((proc,log))
try:
 while any(q.poll() is None for q,_ in jobs):
  if any(q.poll() not in [None,0] for q,_ in jobs):raise RuntimeError('Collection failed;inspect per-scene logs')
  time.sleep(1)
 assert all(q.returncode==0 for q,_ in jobs)
finally:
 for q,log in jobs:
  if q.poll() is None:q.terminate()
  log.close()
rows=[json.loads((c.OUT/'jitter_groups'/f'{r["phase"]}_{r["sequence"]}.json').read_text()) for r in p['inputs']];assert sum(r['groups'] for r in rows if r['phase']=='train')>0,'No reliable long-gap training labels;do not invent labels';c.save(c.OUT/'jitter_inventory.json',rows);print('ALL JITTER COLLECTION COMPLETE',[(r['phase'],r['scene'],r['groups']) for r in rows],flush=True)
