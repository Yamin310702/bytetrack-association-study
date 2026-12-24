"""Resumable two-worker cache/four-worker replay; no training or tuning."""
from pathlib import Path
import subprocess,sys,time,json,hashlib,datetime
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';PYTHON=sys.executable;METRIC_PYTHON='/opt/homebrew/Caskroom/miniforge/base/bin/python'
def save(name,v):(OUT/name).write_text(json.dumps(v,indent=2))
def stage(step,n):
 save('pipeline_status.json',dict(stage=step,workers=n,started_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),training=False));jobs=[]
 for i in range(n):
  log=(HERE/f'{step}_{i}.log').open('a');p=subprocess.Popen([PYTHON,str(HERE/'run.py'),'--step',step,'--partition',str(i)],stdout=log,stderr=subprocess.STDOUT);jobs.append((p,log))
 try:
  while any(p.poll() is None for p,_ in jobs):
   if any(p.poll() not in [None,0] for p,_ in jobs):raise RuntimeError(f'{step} workerfailed;inspectlogs;completedoutputsretained')
   time.sleep(1)
  assert all(p.returncode==0 for p,_ in jobs),step
 finally:
  for p,log in jobs:
   if p.poll() is None:p.terminate()
   log.close()
 print('STAGE COMPLETE',step,flush=True)
def main():
 stage('cache',2);stage('replay',4);seqs=json.loads((OUT/'readiness.json').read_text())['sequences'];entries=json.loads((OUT/'methods.json').read_text());assert len(entries)==8 and len(seqs)==19
 for e in entries:
  for s in seqs:
   p=OUT/'trackers'/e['method']/'data'/f"{s['sequence']}.txt";meta=json.loads(p.with_suffix('.json').read_text());assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['prediction_sha256']
 save('tracking_complete.json',dict(methods=8,sequences=19,frames_per_method=sum(s['frames'] for s in seqs),GT_used=False,all152_outputs_verified=True))
 save('pipeline_status.json',dict(stage='metrics',training=False));subprocess.run([METRIC_PYTHON,str(HERE/'evaluate.py')],check=True,stdout=(HERE/'evaluate.log').open('w'),stderr=subprocess.STDOUT)
 save('pipeline_status.json',dict(stage='primary_metrics_complete',training=False,finished_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()));print('PRIMARY19 METRICS COMPLETE',flush=True)
if __name__=='__main__':main()
