from pathlib import Path
import subprocess,json,time,hashlib
H=Path(__file__).resolve().parent;O=H/'results';PY='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';NATIVE='/opt/homebrew/Caskroom/miniforge/base/bin/python'
def stage(name,python=PY):
 print('RUN',name,flush=True)
 with (H/(Path(name).stem+'.log')).open('a') as h:subprocess.run([python,str(H/name)],stdout=h,stderr=subprocess.STDOUT,check=True)
def seeds(script,python):
 jobs=[];handles=[]
 for seed in [20261201,20261202,20261203]:
  handle=(H/f'{Path(script).stem}_s{seed}.log').open('w');handles.append(handle);jobs.append(subprocess.Popen([python,str(H/script),'--seed',str(seed)],stdout=handle,stderr=subprocess.STDOUT));print('START',script,seed,flush=True)
 for j in jobs:assert j.wait()==0,'Stage failed: '+script
 for h in handles:h.close()
def main():
 while not (O/'examples_lock.json').exists():time.sleep(5)
 seeds('simulate.py',PY);seeds('label.py',NATIVE)
 (O/'labels_lock.json').write_text(json.dumps({str(seed):hashlib.sha256((O/f'labels_s{seed}.json').read_bytes()).hexdigest() for seed in [20261201,20261202,20261203]},indent=2))
 seeds('train.py',PY);stage('replay.py');stage('evaluate.py',NATIVE);stage('report.py',NATIVE);stage('verify.py',NATIVE);print('COMPLETE',O/'report_my.html',flush=True)
if __name__=='__main__':main()
