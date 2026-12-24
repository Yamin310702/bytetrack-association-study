"""Resume the descriptive audit; never changes tracking or model policies."""
from pathlib import Path
import argparse,subprocess
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';TORCH='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';DATA='/opt/homebrew/Caskroom/miniforge/base/bin/python'
def run(runtime,script,*args):subprocess.run([runtime,str(HERE/script),*args],cwd=HERE,check=True)
def main():
 a=argparse.ArgumentParser();a.add_argument('--step',choices=['all','check','prepare','audit','activation','report'],default='all');v=a.parse_args()
 if not(HERE/'trace_tracker.py').exists():run(DATA,'generate_trace.py')
 if v.step=='check':subprocess.run([TORCH,'-m','unittest','test_trace.py'],cwd=HERE,check=True)
 if v.step=='prepare' or v.step=='all' and not(OUT/'reference_checks.json').exists():run(DATA,'prepare_gt.py')
 if v.step=='audit' or v.step=='all' and not(OUT/'FN_cases.csv').exists():run(TORCH,'audit.py')
 if v.step=='activation' or v.step=='all' and not(OUT/'activation_summary.json').exists():run(DATA,'activation_audit.py')
 if v.step in ['all','report']:run(DATA,'report.py')
if __name__=='__main__':main()
