import bootstrap82 as b
import subprocess
TORCH='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';NATIVE='/opt/homebrew/Caskroom/miniforge/base/bin/python'
def run(exe,script):
 with (b.HERE/(script+'.log')).open('w') as h:subprocess.run([exe,str(b.HERE/(script+'.py'))],stdout=h,stderr=subprocess.STDOUT,check=True)
 print('DONE',script,flush=True)
if __name__=='__main__':
 p=b.freeze();print('PLAN FROZEN',b.sha(b.OUT/'plan.json'),flush=True)
 with (b.HERE/'data82.log').open('w') as h:subprocess.run([TORCH,'-c','import data82; data82.specs()'],cwd=b.HERE,stdout=h,stderr=subprocess.STDOUT,check=True)
 run(TORCH,'train82');run(TORCH,'infer82');run(NATIVE,'evaluate82');print('JOINT TRAINING AND TRACKING COMPLETED',flush=True)
