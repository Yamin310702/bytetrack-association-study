import common as c
import sys,subprocess,time,json
plan=c.verify();queue=list(plan['inputs']);jobs=[];done=[]
try:
 while queue or jobs:
  while queue and len(jobs)<2:
   e=queue.pop(0);h=(c.HERE/f'extract_{e["sequence"]}.log').open('w');p=subprocess.Popen([sys.executable,str(c.HERE/'extract.py'),'--scene',e['sequence']],stdout=h,stderr=subprocess.STDOUT);jobs.append((p,h,e))
  for p,h,e in list(jobs):
   if p.poll() is None:continue
   assert p.returncode==0,'Extraction failed;inspect '+e['sequence'];h.close();jobs.remove((p,h,e));q=dict(e);q['cache_sha256']=q['features_sha256']=c.sha(e['cache']);done.append(q)
  time.sleep(1)
finally:
 for p,h,e in jobs:
  if p.poll() is None:p.terminate()
  h.close()
c.save(c.OUT/'ready_inputs.json',sorted(done,key=lambda r:r['sequence']));print('ALL1394 FRAMES EXTRACTED',flush=True)
