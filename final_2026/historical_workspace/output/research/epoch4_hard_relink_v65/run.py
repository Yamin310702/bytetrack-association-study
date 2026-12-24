"""Continue current V65 collection/training/evaluation; inference jobs run separately."""
from pathlib import Path
import subprocess,concurrent.futures
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';PY='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';NATIVE='/opt/homebrew/Caskroom/miniforge/base/bin/python'
def run(file,python=PY,args=(),logname=None):
 print('RUN',file,*args,flush=True)
 with (HERE/(logname or (Path(file).stem+'.log'))).open('a') as log:subprocess.run([python,str(HERE/file),*args],stdout=log,stderr=subprocess.STDOUT,check=True)
def train(seed):
 if not all((OUT/'models'/arm/f's{seed}'/'summary.json').exists() for arm in ['replay_head','e4_strict','e4_hard']):run('train.py',args=('--seed',str(seed)),logname=f'train_s{seed}.log')
def main():
 if not (OUT/'inventory.json').exists():run('collect.py')
 if not (OUT/'hardness.json').exists():run('hardness.py')
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(train,[20261201,20261202,20261203]))
 if not (OUT/'replay_checks.json').exists():run('replay.py')
 if not (OUT/'tracking/validation_development_half/metrics.csv').exists():run('evaluate.py',NATIVE)
 if not (OUT/'audit_checks.json').exists():run('audit.py')
 run('report.py',NATIVE);run('verify.py');print('COMPLETE',OUT/'report_my.html',flush=True)
if __name__=='__main__':main()
