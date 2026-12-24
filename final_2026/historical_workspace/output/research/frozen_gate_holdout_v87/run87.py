import common87 as a,subprocess
assert not (a.OUT/'forward_started.json').exists();a.verify()
for exe,name in [('/Library/Frameworks/Python.framework/Versions/3.14/bin/python3','infer87'),('/opt/homebrew/Caskroom/miniforge/base/bin/python','evaluate87'),('/opt/homebrew/Caskroom/miniforge/base/bin/python','analyse87')]:
 with (a.H/(name+'.log')).open('w') as h:subprocess.run([exe,str(a.H/(name+'.py'))],stdout=h,stderr=subprocess.STDOUT,check=True)
 print('DONE',name,flush=True)
