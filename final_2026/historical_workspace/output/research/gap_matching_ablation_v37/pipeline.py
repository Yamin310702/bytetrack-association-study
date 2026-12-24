from pathlib import Path
import subprocess,json,time,sys
b=Path(__file__).resolve().parent;gaps=json.loads((b/'results/plan.json').read_text())['gaps'];assert (b/'results/rule_tests.json').exists();jobs=[]
for gap in gaps:
 log=(b/f'g{gap}.log').open('a');p=subprocess.Popen([sys.executable,str(b/'run.py'),'--gap',str(gap)],stdout=log,stderr=subprocess.STDOUT);jobs.append((p,log))
try:
 while any(p.poll() is None for p,_ in jobs):
  if any(p.poll() not in [None,0] for p,_ in jobs):raise RuntimeError('Ablation worker failed;inspect gap logs')
  time.sleep(1)
 assert all(p.returncode==0 for p,_ in jobs)
finally:
 for p,log in jobs:
  if p.poll() is None:p.terminate()
  log.close()
print('ALL5 GAP WORKERS COMPLETE',flush=True)
with (b/'evaluate.log').open('w') as log:subprocess.run(['/opt/homebrew/Caskroom/miniforge/base/bin/python',str(b/'evaluate.py')],check=True,stdout=log,stderr=subprocess.STDOUT)
print('METRICS COMPLETE',flush=True)
