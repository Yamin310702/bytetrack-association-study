"""Resume the fixed experiment; existing completed training is not rerun by default."""
from pathlib import Path
import argparse,subprocess,sys,json
HERE=Path(__file__).resolve().parent
def run(script,*args):subprocess.run([sys.executable,str(HERE/script),*args],check=True,cwd=HERE)
def main():
 a=argparse.ArgumentParser();a.add_argument('--step',choices=['all','collect','train','evaluate','report'],default='all');v=a.parse_args();out=HERE/'results'
 if v.step=='collect' or v.step=='all' and not(out/'collection.json').exists():run('collect.py')
 if v.step in ['all','train']:
  for seed in [20261201,20261202,20261203]:
   if not all((out/'models'/arm/f's{seed}'/'summary.json').exists() for arm in ['replay_control','hard_replay']):run('train.py','--seed',str(seed))
 if v.step=='evaluate' or v.step=='all' and not(out/'tracking/validation_development_half/combined_metrics.csv').exists():run('evaluate.py')
 if v.step in ['all','report']:run('report.py')
if __name__=='__main__':main()
