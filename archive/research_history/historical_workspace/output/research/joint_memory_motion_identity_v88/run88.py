import common88 as a,subprocess
PY='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';N='/opt/homebrew/Caskroom/miniforge/base/bin/python'
a.freeze()
def run(exe,name,args=[]):
 logfile=a.H/(name+('_'+'_'.join(args) if args else '')+'.log')
 with logfile.open('w') as f:subprocess.run([exe,str(a.H/(name+'.py')),*args],stdout=f,stderr=subprocess.STDOUT,check=True)
 print('DONE',name,args,flush=True)
run(PY,'collect88')
for seed in a.verify()['seeds']:
 for mode in ['frozen_motion','joint']:run(PY,'train88',['--seed',str(seed),'--mode',mode])
run(PY,'infer88');run(N,'evaluate88');run(N,'recover88');print('JOINT EXPERIMENT COMPLETE',flush=True)
