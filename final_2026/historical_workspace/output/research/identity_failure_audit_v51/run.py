from pathlib import Path
import argparse,subprocess,sys
H=Path(__file__).resolve().parent

def call(file):subprocess.run([sys.executable,str(H/file)],check=True)
def main():
 a=argparse.ArgumentParser();a.add_argument('--step',choices=['check','audit','report','all'],default='all');s=a.parse_args().step
 if s in ['check','all']:subprocess.run([sys.executable,'-m','unittest','discover','-s',str(H),'-p','test_logic.py'],check=True)
 if s in ['audit','all']:call('audit.py');call('incoming_probe.py')
 if s in ['report','all']:call('report.py')
if __name__=='__main__':main()
