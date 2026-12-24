import common131 as c
import torch,numpy as np,json,csv,copy,time
from model129 import load,Adapter
from model95 import load as loadbase
from decoder96 import Decoder,export
def main():
 p=c.verify();assert not (c.OUT/'replay_started.json').exists();assert (c.OUT/'training_complete.json').exists();c.save(c.OUT/'replay_started.json',dict(GT_runtime=False,dropout_augmentation_at_runtime=False));torch.set_num_threads(1);arms=['V129','copyinit','no_probe','probe_trained'];methods=[f'{a}_s{s}' for a in arms for s in p['seeds']];files=[];checks=[];layout={};clock=time.perf_counter()
 for seq in p['scenes']:
  N=p['train_end'][seq];layout[seq]=dict(validation_frames=N,first_original_frame=1);base={s:loadbase(next(x['path'] for x in p['models'] if x['seed']==s and x['scene']==seq))[0] for s in p['seeds']};warm={s:load(next(x['path'] for x in p['warmstarts'] if x['seed']==s and x['scene']==seq))[0] for s in p['seeds']};ad={arm:{s:Adapter(base[s],copy.deepcopy(warm[s]) if arm=='copyinit' else warm[s] if arm=='V129' else load(c.OUT/'models'/arm/f's{s}'/f'{seq}.pt')[0],1.) for s in p['seeds']} for arm in arms};dec={a:Decoder(ad[a],{s:p['biases'][str(s)] for s in p['seeds']}) for a in arms};rows={m:[] for m in methods};geometry=0
  for fr in c.data.records(seq):
   if fr['frame']>N:break
   for arm,d in dec.items():
    for m in ad[arm].values():m.bind(fr['extended'])
    for s,out in d.apply(fr['frame'],fr['outputs'],fr['extended']).items():rows[f'{arm}_s{s}'].extend(export(out));geometry+=1
  exact=0
  for method,rr in rows.items():
   f=c.OUT/'tracking/train/MOT17/trackers'/method/'data'/f'{seq}.txt';f.parent.mkdir(parents=True,exist_ok=True)
   with f.open('w',newline='') as h:csv.writer(h).writerows(rr)
   c.save(f.with_suffix('.json'),dict(prediction_sha256=c.sha(f),GT_runtime=False));files.append(dict(path=str(f),sha256=c.sha(f)));arm,s=method.rsplit('_s',1)
   if arm!='probe_trained':
    root=c.control.OUT if arm=='no_probe' else c.data.OUT;ref='decision_margin' if arm=='no_probe' else 'safe100';old=np.loadtxt(root/'tracking/train/MOT17/trackers'/f'{ref}_s{s}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);assert np.array_equal(np.array(rr),old),(method,seq);exact+=1
  for arm,d in dec.items():c.save(c.OUT/'actions'/arm/f'{seq}.json',dict(actions=d.actions,collisions=d.collisions,decisions=d.decisions))
  checks.append(dict(scene=seq,frames=N,control_arrays_exact=exact,geometry_checks=geometry));print('REPLAY',checks[-1],flush=True)
 c.save(c.OUT/'methods.json',methods);c.save(c.OUT/'layout.json',layout);c.save(c.OUT/'prediction_lock.json',dict(files=files,checks=checks,GT_runtime=False,seconds=time.perf_counter()-clock));c.verify()
if __name__=='__main__':main()
