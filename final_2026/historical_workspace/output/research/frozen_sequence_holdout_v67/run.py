"""Resume downstream frozen test after independent cache jobs; no training entry point."""
from pathlib import Path
import subprocess,time,argparse,json
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';PY='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';NATIVE='/opt/homebrew/Caskroom/miniforge/base/bin/python'
def run(file,python=PY):
 print('RUN',file,flush=True)
 with (HERE/(Path(file).stem+'.log')).open('a') as h:subprocess.run([python,str(HERE/file)],stdout=h,stderr=subprocess.STDOUT,check=True)
def main():
 if not (OUT/'readiness.json').exists():run('ready.py')
 p=json.loads((OUT/'frozen_plan.json').read_text())
 while not all((OUT/'cache_checks'/f's{seed}.json').exists() for seed in p['seeds']):time.sleep(10)
 if not (OUT/'replay_checks.json').exists():run('replay.py')
 if not (OUT/'tracking/external/metrics.csv').exists():run('evaluate.py',NATIVE)
 run('report.py',NATIVE);run('verify.py');print('COMPLETE',OUT/'report_my.html',flush=True)
if __name__=='__main__':main()
