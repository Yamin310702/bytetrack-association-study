import boot as b
import subprocess
TORCH='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';NATIVE='/opt/homebrew/Caskroom/miniforge/base/bin/python'
def run(file,python=TORCH,args=None):
 print('START',file,args,flush=True);log=b.HERE/(file.removesuffix('.py')+('' if not args else '_'+'_'.join(str(a) for a in args if not str(a).startswith('--')))+'.log')
 with log.open('w') as h:subprocess.run([python,str(b.HERE/file)]+(args or []),stdout=h,stderr=subprocess.STDOUT,check=True)
 print('FINISH',file,args,flush=True)
def main():
 b.verify() if (b.OUT/'plan.json').exists() else b.freeze();run('test_features.py');run('reconstruct.py')
 for arm in ['temporal','context']:
  for seed in b.verify()['seeds']:run('train.py',args=['--seed',str(seed),'--arm',arm])
 run('check_weights.py')
 run('replay.py');run('evaluate.py',NATIVE);run('report.py',NATIVE);run('verify.py',NATIVE)
if __name__=='__main__':main()
