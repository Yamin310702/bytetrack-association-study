"""Reproduce V92, including evaluator metadata for hash-identical archived controls."""
import common92 as c,subprocess
PY='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';N='/opt/homebrew/Caskroom/miniforge/base/bin/python'
p=c.freeze()
def run(exe,name,args=[]):
 with (c.H/(name+('_'+'_'.join(args) if args else '')+'_reproduction.log')).open('w') as f:subprocess.run([exe,str(c.H/(name+'.py')),*args],stdout=f,stderr=subprocess.STDOUT,check=True)
 print('DONE',name,args,flush=True)
run(PY,'test92')
for seed in p['seeds']:run(PY,'train92',['--seed',str(seed)])
run(PY,'query_audit92');run(PY,'infer92');run(PY,'control_metadata92');run(N,'evaluate92');run(N,'analyse92')
