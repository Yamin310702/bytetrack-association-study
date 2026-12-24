from pathlib import Path
import subprocess,concurrent.futures,argparse,time
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';PY='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';NATIVE='/opt/homebrew/Caskroom/miniforge/base/bin/python'
def run(file,python=PY,args=(),logname=None):
 print('RUN',file,*args,flush=True)
 with (HERE/(logname or Path(file).stem+'.log')).open('a') as h:subprocess.run([python,str(HERE/file),*args],stdout=h,stderr=subprocess.STDOUT,check=True)
def train(seed):
 if not all((OUT/'models'/arm/f's{seed}'/'summary.json').exists() for arm in ['fixed','adaptive']):run('train.py',args=('--seed',str(seed)),logname=f'train_s{seed}.log')
def main(wait):
 if wait:
  while not (OUT/'inventory.json').exists():time.sleep(10)
 elif not (OUT/'inventory.json').exists():run('collect.py')
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(train,[20261201,20261202,20261203]))
 if not (OUT/'replay_checks.json').exists():run('replay.py')
 if not (OUT/'tracking/validation_development_half/metrics.csv').exists():run('evaluate.py',NATIVE)
 if not (OUT/'audit_summary.json').exists():run('audit.py')
 run('report.py',NATIVE);run('verify.py');print('COMPLETE',OUT/'report_my.html',flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--wait-inventory',action='store_true');main(a.parse_args().wait_inventory)
