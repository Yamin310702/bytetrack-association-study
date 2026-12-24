"""Resume this fixed-budget experiment without overwriting completed runs."""
from pathlib import Path
import subprocess,argparse
HERE=Path(__file__).resolve().parent
TORCH='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3'
METRICS='/opt/homebrew/Caskroom/miniforge/base/bin/python'
def run(runtime,script,*args):subprocess.run([runtime,str(HERE/script),*args],cwd=HERE,check=True)
def main():
 a=argparse.ArgumentParser();a.add_argument('--step',choices=['all','train','infer','evaluate','report'],default='all');args=a.parse_args();out=HERE/'results'
 if args.step in ['all','train']:
  for s in [20261201,20261202,20261203]:
   if not all((out/'models'/arm/f's{s}'/'summary.json').exists() for arm in ['frozen','det_only','det_identity']):run(TORCH,'train.py','--seed',str(s))
 if args.step in ['all','infer']:
  for s in [20261201,20261202,20261203]:
   f=out/f'inference_s{s}.json'
   if not f.exists() or len(__import__('json').loads(f.read_text()))!=6:run(TORCH,'infer.py','--seed',str(s))
 if args.step=='evaluate' or args.step=='all' and not(out/'detection_metrics.csv').exists():run(METRICS,'evaluate.py')
 if args.step in ['all','report']:run(METRICS,'report.py')
if __name__=='__main__':main()
