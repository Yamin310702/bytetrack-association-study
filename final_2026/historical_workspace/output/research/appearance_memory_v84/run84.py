import bootstrap84 as c
import subprocess
PY='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';NATIVE='/opt/homebrew/Caskroom/miniforge/base/bin/python'
def run(exe,name,args=[]):
 logfile=c.HERE/(name+('_'+'_'.join(args) if args else '')+'.log')
 with logfile.open('w') as h:subprocess.run([exe,str(c.HERE/(name+'.py')),*args],stdout=h,stderr=subprocess.STDOUT,check=True)
 print('DONE',name,args,flush=True)
if __name__=='__main__':
 p=c.freeze();print('FROZEN',c.sha(c.OUT/'plan.json'),flush=True);run(PY,'collect84')
 for seed in p['branch_seeds']:
  for mode in ['single','memory8']:run(PY,'train84',['--seed',str(seed),'--mode',mode])
 run(PY,'replay84');run(NATIVE,'evaluate84');run(NATIVE,'recovery84');print('MEMORY TRAINING AND RECOVERY EVALUATION COMPLETE',flush=True)
