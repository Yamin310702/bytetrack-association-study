import common as c
import sys,subprocess,time,json
p=c.verify();jobs=[]
for i in p['inputs']:
 scene=i['sequence'];log=(c.HERE/f'{scene}.log').open('w');proc=subprocess.Popen([sys.executable,str(c.HERE/'collect.py'),'--scene',scene],stdout=log,stderr=subprocess.STDOUT);jobs.append((proc,log))
try:
 while any(p.poll() is None for p,_ in jobs):
  if any(p.poll() not in [None,0] for p,_ in jobs):raise RuntimeError('Collector failed;inspect scene logs')
  time.sleep(1)
 assert all(p.returncode==0 for p,_ in jobs)
finally:
 for p,h in jobs:
  if p.poll() is None:p.terminate()
  h.close()
rows=[json.loads((c.OUT/'groups'/f'train_{i["sequence"]}.json').read_text()) for i in c.verify()['inputs']];c.save(c.OUT/'inventory.json',rows);print('ALL3 LATER TRAINING WINDOWS COLLECTED',flush=True)
