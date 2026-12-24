from pathlib import Path
import subprocess,time,json
H=Path(__file__).resolve().parent;O=H/'results';PY='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';NATIVE='/opt/homebrew/Caskroom/miniforge/base/bin/python'
def run(name,python=PY):
 print('RUN',name,flush=True)
 with (H/(Path(name).stem+'.log')).open('a') as h:subprocess.run([python,str(H/name)],stdout=h,stderr=subprocess.STDOUT,check=True)
def main():
 while not (O/'collection_lock.json').exists():time.sleep(10)
 p=json.loads((O/'plan.json').read_text());jobs=[];handles=[]
 for seed in p['seeds']:
  if all((O/'models'/arm/f's{seed}'/'summary.json').exists() for arm in p['arms']):continue
  h=(H/f'train_s{seed}.log').open('w');handles.append(h);jobs.append(subprocess.Popen([PY,str(H/'train_v2.py'),'--seed',str(seed)],stdout=h,stderr=subprocess.STDOUT));print('TRAIN START',seed,flush=True)
 for j in jobs:assert j.wait()==0,'Training failed; see seed logs'
 for h in handles:h.close()
 run('replay.py');run('evaluate.py',NATIVE);run('audit_refs_v2.py');run('report.py',NATIVE);run('verify.py');print('COMPLETE',O/'report_my.html',flush=True)
if __name__=='__main__':main()
