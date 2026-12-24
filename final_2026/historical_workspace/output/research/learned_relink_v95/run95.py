import common95 as c,subprocess
PY='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';N='/opt/homebrew/Caskroom/miniforge/base/bin/python'
c.verify()
def run(exe,name,args=[]):
 with (c.H/(name+('_'+'_'.join(args) if args else '')+'.log')).open('w') as f:subprocess.run([exe,str(c.H/(name+'.py')),*args],stdout=f,stderr=subprocess.STDOUT,check=True)
 print('DONE',name,args,flush=True)
run(PY,'test95');run(PY,'train95');run(PY,'infer95',['--phase','oof_train']);run(N,'evaluate95',['--phase','oof_train']);run(N,'select95');run(PY,'infer95',['--phase','internal']);run(N,'evaluate95',['--phase','internal']);print('LEARNED RELINK EXPERIMENT COMPLETE',flush=True)
