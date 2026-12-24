"""Resumable orchestration; checked outputs are not a license to change the locked plan."""
from pathlib import Path
import subprocess,argparse,json
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';PY='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';NATIVE='/opt/homebrew/Caskroom/miniforge/base/bin/python'
def run(file,python=PY,args=()):
 print('RUN',file,*args,flush=True)
 with (HERE/(Path(file).stem+'.log')).open('a') as log:subprocess.run([python,str(HERE/file),*args],stdout=log,stderr=subprocess.STDOUT,check=True)
def main():
 if not (OUT/'inventory.json').exists():run('collect.py')
 for seed in [20261201,20261202,20261203]:
  if not (OUT/'models/learned_relink'/f's{seed}'/'summary.json').exists():run('train.py',args=('--seed',str(seed)))
 if not (OUT/'replay_checks.json').exists():run('replay.py')
 if not (OUT/'tracking/validation_development_half/metrics.csv').exists():run('evaluate.py',NATIVE)
 if not (OUT/'audit_checks.json').exists():run('audit.py')
 run('report.py',NATIVE);run('verify.py');print('COMPLETE',OUT/'report_my.html',flush=True)
if __name__=='__main__':main()
