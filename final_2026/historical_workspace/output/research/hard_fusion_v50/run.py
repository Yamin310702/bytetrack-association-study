from pathlib import Path
import subprocess,sys,argparse
H=Path(__file__).resolve().parent

def run(file,*args):subprocess.run([sys.executable,str(H/file),*args],check=True)
def main():
 a=argparse.ArgumentParser();a.add_argument('--step',choices=['check','collect','fit','report','all'],default='all');s=a.parse_args().step
 if s in ['check','all']:subprocess.run([sys.executable,'-m','unittest','discover','-s',str(H),'-p','test_logic.py'],check=True)
 if s in ['collect','all']:run('collect.py');run('verify_data.py')
 if s in ['fit','all']:
  run('verify_data.py')
  for seed in [20261201,20261202,20261203]:run('train.py','--seed',str(seed))
  run('infer.py')
 if s in ['fit','report','all']:run('report.py')
if __name__=='__main__':main()
