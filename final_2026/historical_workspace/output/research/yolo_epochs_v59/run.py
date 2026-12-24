"""Resume the predeclared epoch study; skip completed training/inference."""
from pathlib import Path
import subprocess,argparse,json
HERE=Path(__file__).resolve().parent;OUT=HERE/'results'
TRAIN='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';REPORT='/opt/homebrew/Caskroom/miniforge/base/bin/python'
def run(runtime,script,*args):subprocess.run([runtime,str(HERE/script),*args],check=True,cwd=HERE)
def main():
 a=argparse.ArgumentParser();a.add_argument('--step',choices=['all','train','infer','evaluate','report'],default='all');v=a.parse_args()
 if v.step in ['all','train']:
  for seed in [20261201,20261202,20261203]:
   if not(OUT/f'training_s{seed}.json').exists():run(TRAIN,'train.py','--seed',str(seed))
 if v.step in ['all','infer']:
  for seed in [20261201,20261202,20261203]:
   path=OUT/f'inference_s{seed}.json'
   if not path.exists() or len(json.loads(path.read_text()))!=10:run(TRAIN,'infer.py','--seed',str(seed))
 if v.step=='evaluate' or v.step=='all' and not(OUT/'detection_metrics.csv').exists():run(REPORT,'evaluate.py')
 if v.step in ['all','report']:run(REPORT,'report.py')
if __name__=='__main__':main()
