from pathlib import Path
import subprocess
HERE=Path(__file__).resolve().parent
TORCH='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';NATIVE='/opt/homebrew/Caskroom/miniforge/base/bin/python'
def main():
 for file,python in [('counts.py',TORCH),('geometry.py',TORCH),('image_checks.py',TORCH),('report.py',NATIVE),('verify.py',NATIVE)]:
  print('START',file,flush=True)
  with (HERE/(file[:-3]+'.log')).open('w') as h:subprocess.run([python,str(HERE/file)],stdout=h,stderr=subprocess.STDOUT,check=True)
  print('FINISH',file,flush=True)
if __name__=='__main__':main()
