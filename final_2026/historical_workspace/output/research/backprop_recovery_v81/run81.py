from pathlib import Path
import subprocess,sys,json
HERE=Path(__file__).resolve().parent;TORCH='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';NATIVE='/opt/homebrew/Caskroom/miniforge/base/bin/python'
def run(exe,name,args=[]):
 with (HERE/(Path(name).stem+'_'+('_'.join(args) or 'main')+'.log')).open('w') as h:subprocess.run([exe,str(HERE/name),*args],stdout=h,stderr=subprocess.STDOUT,check=True)
 print('DONE',name,args,flush=True)
if __name__=='__main__':
 import bootstrap81 as b
 p=b.freeze();print('PLAN FROZEN',b.sha(b.OUT/'plan.json'),flush=True)
 for s in p['seeds']:run(TORCH,'train81.py',['--seed',str(s)])
 run(TORCH,'replay81.py');run(NATIVE,'evaluate81.py');print('TRAINING AND VALIDATION DONE',flush=True)
