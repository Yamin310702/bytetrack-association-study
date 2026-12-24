"""Resume finished training via independent scene workers; no tuning."""
from pathlib import Path
import subprocess,json,hashlib,shutil,csv
H=Path(__file__).resolve().parent;R=H/'results';PY='/Library/Frameworks/Python.framework/Versions/3.14/bin/python3';NATIVE='/opt/homebrew/Caskroom/miniforge/base/bin/python'
jobs=[('frozen_motion','all')]+[('joint_motion',f'MOT17-{s}-FRCNN') for s in ['04','05','11']]
hash=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
(R/'orchestration_amendment.json').write_text(json.dumps(dict(reason='Parallelize independent scenes after slow serial fresh OSNet inference; no model or scientific protocol changes. Restart inference only; training not repeated.',original_plan_sha256=hash(R/'plan.json'),worker_sha256=hash(H/'run82_worker.py'),joint_scientific_code_sha256=hash(H/'infer82.py'),jobs=jobs,CPU_threads_per_job=1,all_original_frames_and_methods_retained=True),indent=2))
procs=[]
for arm,scene in jobs:
 f=(H/f'worker_{arm}_{scene}.log').open('w');q=subprocess.Popen([PY,str(H/'run82_worker.py'),arm,scene],stdout=f,stderr=subprocess.STDOUT);procs.append((q,f,arm,scene));print('START',q.pid,arm,scene,flush=True)
checks=[];methods=[];layout={};corrections=[]
for q,f,arm,scene in procs:
 code=q.wait();f.close();assert code==0,(arm,scene,code);job=R/'jobs'/f'{arm}_{scene}';assert (job/'worker_complete.json').exists();checks+=json.loads((job/'inference_checks.json').read_text());methods+=json.loads((job/'methods.json').read_text());layout.update(json.loads((job/'layout.json').read_text()));src=job/'tracking/validation/MOT17/trackers';dst=R/'tracking/validation/MOT17/trackers'
 for method in src.iterdir():
  for file in (method/'data').glob('*'):
   target=dst/method.name/'data'/file.name;target.parent.mkdir(parents=True,exist_ok=True)
   if target.exists():assert hash(target)==hash(file),(target,'rerun mismatch')
   else:shutil.copyfile(file,target)
 if (job/'motion_corrections.csv').exists():corrections+=list(csv.DictReader((job/'motion_corrections.csv').open()))
 cache=job/'cache'
 for folder in cache.iterdir():
  target=R/'cache'/folder.name;target.mkdir(parents=True,exist_ok=True)
  for file in folder.iterdir():shutil.copyfile(file,target/file.name)
 print('MERGED',arm,scene,flush=True)
for name,data in [('inference_checks.json',checks),('methods.json',list(dict.fromkeys(methods))),('layout.json',layout)]: (R/name).write_text(json.dumps(data,indent=2))
with (R/'motion_corrections.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(corrections[0]));w.writeheader();w.writerows(corrections)
with (H/'evaluate82.log').open('w') as f:subprocess.run([NATIVE,str(H/'evaluate82.py')],stdout=f,stderr=subprocess.STDOUT,check=True)
print('PARALLEL INFERENCE + EVALUATION COMPLETE',flush=True)
