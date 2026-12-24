"""Resumable extraction -> collection -> verified review artifacts. No training."""
import common as c
import sys,time,json,subprocess,argparse,hashlib

def valid_cache(e):
 p=c.Path(e['cache']);m=p.with_suffix('.json')
 if not p.exists() or not m.exists():return False
 d=json.loads(m.read_text());assert c.sha(p)==d['sha256'] and d['detector_sha256']==c.verify()['frozen_detector']['sha256'];return True

def main(wait):
 plan=c.verify()
 if wait:
  while not all(c.Path(e['cache']).with_suffix('.json').exists() for e in plan['inputs']):time.sleep(2)
 else:
  pending=[e for e in plan['inputs'] if not valid_cache(e)];jobs=[]
  try:
   while pending or jobs:
    while pending and len(jobs)<2:
     e=pending.pop(0);h=(c.HERE/f'extract_{e["sequence"]}.log').open('a');p=subprocess.Popen([sys.executable,str(c.HERE/'extract.py'),'--scene',e['sequence']],stdout=h,stderr=subprocess.STDOUT);jobs.append((p,h))
    for p,h in list(jobs):
     if p.poll() is None:continue
     assert p.returncode==0,'Extraction error';h.close();jobs.remove((p,h))
    time.sleep(1)
  finally:
   for p,h in jobs:
    if p.poll() is None:p.terminate()
    h.close()
 ready=[]
 for e in plan['inputs']:
  assert valid_cache(e);q=dict(e);q['cache_sha256']=q['features_sha256']=c.sha(e['cache']);ready.append(q)
 tmp=c.OUT/'ready_inputs.tmp.json';c.save(tmp,ready);tmp.replace(c.OUT/'ready_inputs.json');jobs=[]
 try:
  for e in ready:
   path=c.OUT/'groups'/f'train_{e["sequence"]}.npz';m=path.with_suffix('.json')
   if m.exists():assert c.sha(path)==json.loads(m.read_text())['sha256'];continue
   h=(c.HERE/f'{e["sequence"]}.log').open('a');p=subprocess.Popen([sys.executable,str(c.HERE/'collect.py'),'--scene',e['sequence']],stdout=h,stderr=subprocess.STDOUT);jobs.append((p,h))
  while any(p.poll() is None for p,h in jobs):
   if any(p.poll() not in [None,0] for p,h in jobs):raise RuntimeError('Collection failed')
   time.sleep(1)
  assert all(p.returncode==0 for p,h in jobs)
 finally:
  for p,h in jobs:
   if p.poll() is None:p.terminate()
   h.close()
 c.save(c.OUT/'inventory.json',[json.loads((c.OUT/'groups'/f'train_{e["sequence"]}.json').read_text()) for e in ready]);steps=[('verify.py','/opt/homebrew/Caskroom/miniforge/base/bin/python'),('review.py',sys.executable),('report.py',sys.executable)]
 for name,python in steps:
  print('STAGE',name,flush=True)
  with (c.HERE/(name.replace('.py','.log'))).open('w') as h:subprocess.run([python,str(c.HERE/name)],stdout=h,stderr=subprocess.STDOUT,check=True)
 print('ALL EXTRACTION,COLLECTION,VERIFICATION,REPORT COMPLETE',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--wait-for-extraction',action='store_true');main(p.parse_args().wait_for_extraction)
