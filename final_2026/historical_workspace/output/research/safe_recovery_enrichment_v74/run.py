from pathlib import Path
import subprocess,json,time
H=Path(__file__).resolve().parent;O=H/'results';PY='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';NATIVE='/opt/homebrew/Caskroom/miniforge/base/bin/python'
def stage(name,python=PY):
 print('RUN',name,flush=True)
 with (H/(Path(name).stem+'.log')).open('a') as h:subprocess.run([python,str(H/name)],stdout=h,stderr=subprocess.STDOUT,check=True)
def seeds(name,python):
 jobs=[];handles=[]
 for seed in [20261201,20261202,20261203]:
  h=(H/f'{Path(name).stem}_s{seed}.log').open('w');handles.append(h);jobs.append(subprocess.Popen([python,str(H/name),'--seed',str(seed)],stdout=h,stderr=subprocess.STDOUT));print('START',name,seed,flush=True)
 for j in jobs:assert j.wait()==0,name+' failed'
 for h in handles:h.close()
def main():
 while not (O/'extra_examples.pkl').exists():time.sleep(5)
 seeds('simulate.py',PY);seeds('label.py',NATIVE);stage('assemble.py');seeds('train.py',PY);stage('replay.py');stage('evaluate.py',NATIVE);stage('report.py',NATIVE);stage('verify.py',NATIVE);print('COMPLETE',O/'report_my.html',flush=True)
if __name__=='__main__':main()
