import bootstrap83 as c
import subprocess
TORCH='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';NATIVE='/opt/homebrew/Caskroom/miniforge/base/bin/python'
def run(exe,name):
 with (c.HERE/(name+'.log')).open('w') as h:subprocess.run([exe,str(c.HERE/(name+'.py'))],stdout=h,stderr=subprocess.STDOUT,check=True)
 print('DONE',name,flush=True)
if __name__=='__main__':
 c.freeze();print('PLAN FROZEN',c.sha(c.OUT/'plan.json'),flush=True)
 run(TORCH,'official83');run(TORCH,'audit83');run(TORCH,'benchmark83');run(NATIVE,'evaluate83');print('ALL THREE PRIORITIES COMPUTED',flush=True)
