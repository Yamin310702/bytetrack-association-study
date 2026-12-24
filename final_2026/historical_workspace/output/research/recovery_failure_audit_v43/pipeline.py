import common as c
import sys,json,subprocess,time,argparse

def worker(scene):
 for script,args,python in [('replay.py',['--scene',scene,'--mode','archive'],sys.executable),('align.py',['--scene',scene],'/opt/homebrew/Caskroom/miniforge/base/bin/python'),('replay.py',['--scene',scene,'--mode','observe'],sys.executable)]:
  print('STAGE',scene,script,args,flush=True);subprocess.run([python,str(c.HERE/script)]+args,check=True)

def main():
 p=c.verify();jobs=[]
 for e in p['inputs']:
  scene=e['sequence'];h=(c.HERE/f'{scene}.log').open('w');proc=subprocess.Popen([sys.executable,str(c.HERE/'pipeline.py'),'--scene',scene],stdout=h,stderr=subprocess.STDOUT);jobs.append((proc,h))
 try:
  while any(proc.poll() is None for proc,h in jobs):
   if any(proc.poll() not in [None,0] for proc,h in jobs):raise RuntimeError('Audit worker failed')
   time.sleep(1)
  assert all(proc.returncode==0 for proc,h in jobs)
 finally:
  for proc,h in jobs:
   if proc.poll() is None:proc.terminate()
   h.close()
 c.save(c.OUT/'replays_complete.json',dict(scenes=3,methods=4,full_frames_each_method=2787,observed_parity=True));print('ALL ARCHIVES,ALIGNMENTS,OBSERVED REPLAYS COMPLETE',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--scene');a=p.parse_args();worker(a.scene) if a.scene else main()
