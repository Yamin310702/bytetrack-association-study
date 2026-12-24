import common85 as a,subprocess
PY='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';N='/opt/homebrew/Caskroom/miniforge/base/bin/python'
assert (a.H/'handoff/checks.json').exists(),'Complete first-handoff audit before starting gap intervention'
a.freeze()
for exe,name in [(PY,'infer85'),(N,'evaluate85'),(N,'recover85')]:
 with (a.H/(name+'.log')).open('w') as f:subprocess.run([exe,str(a.H/(name+'.py'))],stdout=f,stderr=subprocess.STDOUT,check=True)
 print('DONE',name,flush=True)
