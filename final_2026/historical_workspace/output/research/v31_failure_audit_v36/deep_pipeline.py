from pathlib import Path
import subprocess,sys,json,time
b=Path(__file__).resolve().parent;scenes=json.loads((b/'results/summary.json').read_text())['deep_scenes'];jobs=[]
for seq in scenes:
 log=(b/f'{seq}.log').open('w');p=subprocess.Popen([sys.executable,str(b/'deep_replay.py'),'--scene',seq],stdout=log,stderr=subprocess.STDOUT);jobs.append((p,log))
try:
 while any(p.poll() is None for p,_ in jobs):
  if any(p.poll() not in [None,0] for p,_ in jobs):raise RuntimeError('Observer failed;inspect scene logs')
  time.sleep(1)
 assert all(p.returncode==0 for p,_ in jobs)
finally:
 for p,log in jobs:
  if p.poll() is None:p.terminate()
  log.close()
print('ALL3 OBSERVER PARITY CHECKS COMPLETE',flush=True)
