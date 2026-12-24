import common90 as c,subprocess
PY='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';N='/opt/homebrew/Caskroom/miniforge/base/bin/python'
p=c.freeze()
def run(exe,name,args=[]):
 log=c.H/(name+('_'+'_'.join(args) if args else '')+'.log')
 with log.open('w') as fh:subprocess.run([exe,str(c.H/(name+'.py')),*args],stdout=fh,stderr=subprocess.STDOUT,check=True)
 print('DONE',name,args,flush=True)
run(PY,'test90');run(PY,'collect90')
for s in p['seeds']:
 for v in p['variants']:run(PY,'train90',['--seed',str(s),'--variant',v])
run(PY,'infer90');run(N,'evaluate90');print('PREFIX EXPERIMENT COMPLETE',flush=True)
