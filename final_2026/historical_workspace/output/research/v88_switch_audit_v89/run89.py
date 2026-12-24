import common89 as c,subprocess
c.verify();PY='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';N='/opt/homebrew/Caskroom/miniforge/base/bin/python'
for exe,name in [(PY,'trace89'),(N,'evaluate89'),(N,'recover89')]:
 with (c.H/(name+'.log')).open('w') as f:subprocess.run([exe,str(c.H/(name+'.py'))],stdout=f,stderr=subprocess.STDOUT,check=True)
 print('DONE',name,flush=True)
print('AUDIT PIPELINE COMPLETE',flush=True)
