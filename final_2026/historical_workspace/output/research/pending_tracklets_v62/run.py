from pathlib import Path
import subprocess,argparse
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';TORCH='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';DATA='/opt/homebrew/Caskroom/miniforge/base/bin/python'
def run(runtime,script,*args):subprocess.run([runtime,str(HERE/script),*args],cwd=HERE,check=True)
def main():
 a=argparse.ArgumentParser();a.add_argument('--step',choices=['all','check','replay','evaluate','audit','report','verify'],default='all');v=a.parse_args()
 if not(HERE/'pending_tracker.py').exists():run(DATA,'generate_tracker.py')
 if v.step=='check':subprocess.run([TORCH,'-m','unittest','test_pending.py'],cwd=HERE,check=True)
 if v.step=='replay' or v.step=='all' and not(OUT/'replay_checks.json').exists():run(TORCH,'replay.py')
 if v.step=='evaluate' or v.step=='all' and not(OUT/'tracking/validation_development_half/combined_metrics.csv').exists():run(DATA,'evaluate.py')
 if v.step=='audit' or v.step=='all' and not(OUT/'audit_summary.json').exists():run(DATA,'audit.py')
 if v.step in ['all','report']:run(DATA,'report.py')
 if v.step in ['all','verify']:run(DATA,'verify.py')
if __name__=='__main__':main()
