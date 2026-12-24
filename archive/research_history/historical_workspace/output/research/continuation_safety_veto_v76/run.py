import boot as b
import subprocess,concurrent.futures
TORCH='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';NATIVE='/opt/homebrew/Caskroom/miniforge/base/bin/python'
def run(file,python=TORCH,seed=None):
 args=[python,str(b.HERE/file)]+([] if seed is None else ['--seed',str(seed)])
 if file in ['simulate.py','train.py']:
  # NumPy2.5 native evaluator pickle arrays need the equivalent1.26 module aliases.
  code="import sys;import numpy.core.numeric as nn;import numpy.core.multiarray as nm;sys.modules['numpy._core.numeric']=nn;sys.modules['numpy._core.multiarray']=nm;sys.path.insert(0,sys.argv[1]);import boot as b;"
  if file=='simulate.py':code+="b.module('collect',b.HERE/'collect.py');"
  code+=f"m=b.module('v76_entry',b.HERE/{file!r});m.main(int(sys.argv[2]))"
  args=[python,'-c',code,str(b.HERE),str(seed)]
 log=b.HERE/(file.removesuffix('.py')+('' if seed is None else f'_s{seed}')+'.log');print('START',file,seed,flush=True)
 with log.open('w') as h:subprocess.run(args,stdout=h,stderr=subprocess.STDOUT,check=True)
 print('FINISH',file,seed,flush=True)
def main(resume=False):
 if not resume:
  b.verify() if (b.OUT/'plan.json').exists() else b.freeze()
  run('test_policy.py');run('collect.py');run('mine.py',NATIVE)
 else:b.verify()
 code="import sys,pickle,json,hashlib,numpy as np;import numpy.core.numeric as nn,numpy.core.multiarray as nm;sys.modules['numpy._core.numeric']=nn;sys.modules['numpy._core.multiarray']=nm;sys.path.insert(0,sys.argv[1]);import boot as b;rows=pickle.load((b.OUT/'extra.pkl').open('rb'));h=hashlib.sha256();[(h.update(r['features'].tobytes()),h.update(r['case'].encode())) for r in rows];b.save(b.OUT/('pickle_check_'+sys.argv[2]+'.json'),dict(numpy=np.__version__,rows=len(rows),features_shape=[len(rows),30],raw_feature_bytes_sha256=h.hexdigest()))"
 for python,label in [(TORCH,'torch'),(NATIVE,'native')]:subprocess.run([python,'-c',code,str(b.HERE),label],check=True)
 b.save(b.OUT/'import_bootstrap.json',dict(reason='Bind own collect.export; alias NumPy2 pickle module names to equivalent NumPy1.26 array reconstructors for Torch runtime.',native_numpy='2.5.4',torch_runtime_numpy='1.26.4',scientific_sources_unchanged=True,before_any_simulation_or_optimizer=True,collection_and_selected_contexts_unchanged=True))
 with concurrent.futures.ThreadPoolExecutor(3) as pool:
  futures=[pool.submit(run,'simulate.py',TORCH,s) for s in b.verify()['seeds']]
  for f in futures:f.result()
 for s in b.verify()['seeds']:run('label.py',NATIVE,s)
 run('assemble.py',NATIVE)
 for s in b.verify()['seeds']:run('train.py',TORCH,s)
 run('extract_training_diagnostic.py')
 run('replay.py');run('evaluate.py',NATIVE);run('report.py',NATIVE);run('verify.py',NATIVE)
if __name__=='__main__':
 import argparse
 a=argparse.ArgumentParser();a.add_argument('--resume-simulation',action='store_true');main(a.parse_args().resume_simulation)
