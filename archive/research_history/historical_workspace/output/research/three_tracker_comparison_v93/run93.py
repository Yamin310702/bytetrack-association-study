import common93 as c,subprocess
PY='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';N='/opt/homebrew/Caskroom/miniforge/base/bin/python';p=c.freeze()
def run(exe,name):
 with (c.H/(name+'.log')).open('w') as f:subprocess.run([exe,str(c.H/(name+'.py'))],stdout=f,stderr=subprocess.STDOUT,check=True)
 print('DONE',name,flush=True)
run(PY,'replay93');run(N,'evaluate93');run(N,'audit93');run(PY,'benchmark93');print('SAME YOLO COMPARISON COMPLETE',flush=True)
