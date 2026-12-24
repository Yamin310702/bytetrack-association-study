import boot as b
import subprocess
TORCH='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';NATIVE='/opt/homebrew/Caskroom/miniforge/base/bin/python'
def main():
 b.verify() if (b.OUT/'plan.json').exists() else b.freeze()
 for name,python in [('gate_audit.py',TORCH),('scores.py',TORCH),('report.py',NATIVE),('verify.py',NATIVE)]:
  print('START',name,flush=True)
  with (b.HERE/(name[:-3]+'.log')).open('w') as h:subprocess.run([python,str(b.HERE/name)],stdout=h,stderr=subprocess.STDOUT,check=True)
  print('FINISH',name,flush=True)
if __name__=='__main__':main()
