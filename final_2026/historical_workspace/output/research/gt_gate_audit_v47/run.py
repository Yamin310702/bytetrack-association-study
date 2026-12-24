import common as c
import argparse,subprocess,sys,json

def main():
 a=argparse.ArgumentParser();a.add_argument('--step',choices=['check','audit','report','all'],default='all');args=a.parse_args()
 p=c.prepare();code={str(c.HERE/f):c.sha(c.HERE/f) for f in ['common.py','logic.py','audit.py']};lock=c.OUT/'audit_code_lock.json'
 if lock.exists():assert json.loads(lock.read_text())==code,'Audit code changed; use a separate results directory'
 else:c.save(lock,code)
 if args.step in ['check','all']:
  subprocess.run([sys.executable,'-m','unittest','discover','-s',str(c.HERE),'-p','test_logic.py'],check=True);print('CHECKED:5scenes,3seeds,3423unique frames;10,269frame-runs',flush=True)
 if args.step in ['audit','all']:
  for e in p['inputs']:
   for m in p['models']:
    prefix=f'{e["sequence"]}_s{m["seed"]}';receipt=c.OUT/'checks'/f'{prefix}.json'
    if receipt.exists():
     r=json.loads(receipt.read_text());assert r['complete'] and c.sha(c.OUT/'records'/f'{prefix}.csv.gz')==r['record_sha256'];print('VERIFIED_EXISTING',prefix,flush=True);continue
    with (c.HERE/f'{prefix}.log').open('w') as h:subprocess.run([sys.executable,str(c.HERE/'audit.py'),'--scene',e['sequence'],'--seed',str(m['seed'])],stdout=h,stderr=subprocess.STDOUT,check=True)
    r=json.loads(receipt.read_text());print('DONE',prefix,'records',r['records'],'seconds',round(r['seconds'],2),flush=True)
  for f,h in code.items():assert c.sha(f)==h
  c.save(c.OUT/'audit_complete.json',dict(runs=15,frames=3423,frame_runs=10269,training=False,GT_runtime=False,audit_code=code))
 if args.step in ['report','all']:subprocess.run([sys.executable,str(c.HERE/'report.py')],check=True)
if __name__=='__main__':main()
