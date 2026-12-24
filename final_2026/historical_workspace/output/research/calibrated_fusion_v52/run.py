from pathlib import Path
import argparse,subprocess,sys
H=Path(__file__).resolve().parent

def call(file,*args):subprocess.run([sys.executable,str(H/file),*args],check=True)
def main():
 a=argparse.ArgumentParser();a.add_argument('--step',choices=['check','train','evaluate','report','all'],default='all');s=a.parse_args().step
 if s in ['check','all']:subprocess.run([sys.executable,'-m','unittest','discover','-s',str(H),'-p','test_calibration.py'],check=True)
 if s in ['train','all']:
  for seed in [20261201,20261202,20261203]:call('train.py','--seed',str(seed))
 if s in ['evaluate','all']:call('infer.py');call('diagnostics.py')
 if s in ['report','all']:call('report.py')
if __name__=='__main__':main()
