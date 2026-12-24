"""Run or resume the fixed weak-box study, preserving original E4 outputs."""
from pathlib import Path
import argparse,subprocess
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';TORCH='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';METRICS='/opt/homebrew/Caskroom/miniforge/base/bin/python'
def run(runtime,script,*args):subprocess.run([runtime,str(HERE/script),*args],cwd=HERE,check=True)
def main():
 a=argparse.ArgumentParser();a.add_argument('--step',choices=['all','check','extract','replay','evaluate','audit','report'],default='all');v=a.parse_args()
 if not(HERE/'recovery_tracker.py').exists():run(TORCH,'generate_tracker.py')
 if v.step=='check':subprocess.run([TORCH,'-m','unittest','test_recovery.py'],cwd=HERE,check=True)
 if v.step in ['all','extract']:
  for s in [20261201,20261202,20261203]:
   if not(OUT/f'extraction_s{s}.json').exists():run(TORCH,'extract.py','--seed',str(s))
 if v.step=='replay' or v.step=='all' and not(OUT/'replay_checks.json').exists():run(TORCH,'replay.py')
 if v.step=='evaluate' or v.step=='all' and not(OUT/'tracking/validation_development_half/combined_metrics.csv').exists():run(METRICS,'evaluate.py')
 if v.step=='audit' or v.step=='all' and not(OUT/'audit_summary.json').exists():run(METRICS,'audit.py')
 if v.step in ['all','report']:run(METRICS,'report.py')
if __name__=='__main__':main()
