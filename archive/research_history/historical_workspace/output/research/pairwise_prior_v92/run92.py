import common92 as c,subprocess
PY='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';N='/opt/homebrew/Caskroom/miniforge/base/bin/python'
p=c.freeze()
def run(exe,name,args=[]):
 log=c.H/(name+('_'+'_'.join(args) if args else '')+'.log')
 with log.open('w') as fh:subprocess.run([exe,str(c.H/(name+'.py')),*args],stdout=fh,stderr=subprocess.STDOUT,check=True)
 print('DONE',name,args,flush=True)
run(PY,'test92')
for s in p['seeds']:run(PY,'train92',['--seed',str(s)])
run(PY,'infer92');run(N,'evaluate92');print('PAIRWISE PREFIX EXPERIMENT COMPLETE',flush=True)
