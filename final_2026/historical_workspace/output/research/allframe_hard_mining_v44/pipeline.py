import common as c
import sys,subprocess,time,json
p=c.verify();jobs=[]
for e in p['inputs']:
 s=e['sequence'];h=(c.HERE/f'{s}.log').open('w');proc=subprocess.Popen([sys.executable,str(c.HERE/'mine.py'),'--scene',s],stdout=h,stderr=subprocess.STDOUT);jobs.append((proc,h))
try:
 while any(p.poll() is None for p,h in jobs):
  if any(p.poll() not in [None,0] for p,h in jobs):raise RuntimeError('Mining worker failed')
  time.sleep(1)
 assert all(p.returncode==0 for p,h in jobs)
finally:
 for p,h in jobs:
  if p.poll() is None:p.terminate()
  h.close()
c.save(c.OUT/'inventory.json',[json.loads((c.OUT/'groups'/f'{e["sequence"]}.json').read_text()) for e in c.verify()['inputs']]);print('ALL2787FRAMESx3SEEDS_MINED',flush=True)
