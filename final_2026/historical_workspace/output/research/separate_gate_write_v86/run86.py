import common86 as a,subprocess
PY='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';N='/opt/homebrew/Caskroom/miniforge/base/bin/python'
a.freeze()
for exe,name in [(PY,'infer86'),(N,'evaluate86'),(N,'recover86')]:
 with (a.H/(name+'.log')).open('w') as f:subprocess.run([exe,str(a.H/(name+'.py'))],stdout=f,stderr=subprocess.STDOUT,check=True)
 print('DONE',name,flush=True)
