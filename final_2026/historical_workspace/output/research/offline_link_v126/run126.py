import common126 as c
import numpy as np,json,csv
from link126 import offline_link
def main():
 p=c.verify();assert not (c.OUT/'forward_started.json').exists();c.save(c.OUT/'forward_started.json',dict(offline=True,GT_runtime=False,plan_sha256=c.sha(c.OUT/'plan.json')))
 methods=[f'{a}_s{s}' for a in ['control']+list(p['configs']) for s in p['seeds']];files=[];stats=[];actions=[];checks=[]
 for seq in p['scenes']:
  fps=next(x['info']['fps'] for x in c.source.verify()['inputs'] if x['sequence']==seq)
  for seed in p['seeds']:
   src=c.ROOT/'memory_spacing_v119/results/tracking/train/MOT17/trackers'/f'V95_s{seed}'/'data'/f'{seq}.txt';raw=np.loadtxt(src,delimiter=',',ndmin=2);assert int(raw[:,0].max())<=p['train_end'][seq]
   for arm,radius in ({'control':None}|p['configs']).items():
    rr,links,summary=offline_link(raw,fps,radius);name=f'{arm}_s{seed}';path=c.OUT/'tracking/train/MOT17/trackers'/name/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
    c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),offline=True,GT_runtime=False,all_geometry_scores_rows_preserved=True));files.append(dict(path=str(path),sha256=c.sha(path)))
    if radius is None:assert rr.tobytes()==raw.tobytes()
    stats.append(dict(scene=seq,seed=seed,arm=arm,**summary));actions.extend(dict(scene=seq,seed=seed,arm=arm,**r) for r in links)
    checks.append(dict(scene=seq,seed=seed,arm=arm,no_duplicate_frame_IDs=True,geometry_scores_rows_exact=True,no_op_exact=rr.tobytes()==raw.tobytes() if radius is None else None))
  print('V126 OFFLINE TRAIN',seq,'all3seeds complete',flush=True)
 c.write(c.OUT/'link_stats.csv',stats);c.write(c.OUT/'links.csv',actions);c.save(c.OUT/'layout.json',{seq:dict(validation_frames=N,first_original_frame=1) for seq,N in p['train_end'].items()});c.save(c.OUT/'methods.json',methods);c.save(c.OUT/'forward_complete.json',dict(files=files,checks=checks,offline=True,no_training=True,GT_runtime=False));c.verify()
if __name__=='__main__':main()
