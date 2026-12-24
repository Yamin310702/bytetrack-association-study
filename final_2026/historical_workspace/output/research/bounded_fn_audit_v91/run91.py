import common91 as c,subprocess
p=c.freeze();PY='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';N='/opt/homebrew/Caskroom/miniforge/base/bin/python'
for exe,name in [(PY,'prepare91'),(PY,'replay91'),(N,'evaluate91')]:
 with (c.H/(name+'.log')).open('w') as fh:subprocess.run([exe,str(c.H/(name+'.py'))],stdout=fh,stderr=subprocess.STDOUT,check=True)
 print('DONE',name,flush=True)
print('FN AUDIT PIPELINE COMPLETE',flush=True)
