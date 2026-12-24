import common135 as c
import torch,numpy as np,csv,json,shutil,time
from model135 import load
from model129 import load as loadwarm,Adapter
from model95 import load as loadbase
from decoder96 import Decoder,export
def main():
 p=c.verify();assert (c.OUT/'training_complete.json').exists();assert not (c.OUT/'replay_started.json').exists();c.save(c.OUT/'replay_started.json',dict(GT_runtime=False));torch.set_num_threads(1);files=[];checks=[];layout={};methods=[f'{a}_s{s}' for a in list(p['references'])+p['modes'] for s in p['seeds']];clock=time.perf_counter()
 for seq in p['scenes']:
  N=p['train_end'][seq];layout[seq]=dict(validation_frames=N,first_original_frame=1);base={s:loadbase(next(r['path'] for r in p['models'] if r['seed']==s and r['scene']==seq))[0] for s in p['seeds']};warm={s:loadwarm(next(r['path'] for r in p['warmstarts'] if r['seed']==s and r['scene']==seq))[0] for s in p['seeds']};ad={a:{s:Adapter(base[s],warm[s] if a=='copyinit' else load(c.OUT/'models'/a/f's{s}'/f'{seq}.pt')[0],1.) for s in p['seeds']} for a in ['copyinit']+p['modes']};dec={a:Decoder(ad[a],{s:p['biases'][str(s)] for s in p['seeds']}) for a in ad};rows={(a,s):[] for a in ad for s in p['seeds']}
  for fr in c.data.records(seq):
   if fr['frame']>N:break
   for a,d in dec.items():
    for m in ad[a].values():m.bind(fr['extended'])
    for seed,out in d.apply(fr['frame'],fr['outputs'],fr['extended']).items():rows[a,seed].extend(export(out))
  for s in p['seeds']:
   ref=c.parent.OUT/'tracking/train/MOT17/trackers'/f'V129_s{s}'/'data'/f'{seq}.txt';assert np.array_equal(np.array(rows['copyinit',s]),np.loadtxt(ref,delimiter=',',ndmin=2))
  for (a,s),rr in rows.items():
   if a=='copyinit':continue
   path=c.OUT/'tracking/train/MOT17/trackers'/f'{a}_s{s}'/'data'/f'{seq}.txt';path.parent.mkdir(exist_ok=True,parents=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   files.append(dict(path=str(path),sha256=c.sha(path)))
  for ref,old in p['references'].items():
   for s in p['seeds']:
    source=c.parent.OUT/'tracking/train/MOT17/trackers'/f'{old}_s{s}'/'data'/f'{seq}.txt';assert c.sha(source)==p['input_hashes'][str(source)];dest=c.OUT/'tracking/train/MOT17/trackers'/f'{ref}_s{s}'/'data'/f'{seq}.txt';dest.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(source,dest);assert c.sha(dest)==c.sha(source);files.append(dict(path=str(dest),sha256=c.sha(dest)))
  for a,d in dec.items():c.save(c.OUT/'actions'/a/f'{seq}.json',dict(actions=d.actions,collisions=d.collisions,decisions=d.decisions))
  checks.append(dict(scene=seq,frames=N,V129_control_arrays_exact=3,boxes_scores_preserved=True,frozen_reference_files_exact=12));print('REPLAY',seq,'frames',N,'V129 exact3; references exact12',flush=True)
 c.save(c.OUT/'methods.json',methods);c.save(c.OUT/'layout.json',layout);training=json.loads((c.OUT/'training_complete.json').read_text());c.save(c.OUT/'prediction_lock.json',dict(files=files,models=[dict(path=r['model'],sha256=r['sha256']) for r in training['checks']],checks=checks,GT_runtime=False,seconds=time.perf_counter()-clock))
if __name__=='__main__':main()

