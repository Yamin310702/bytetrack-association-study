"""Closed-loop online public-ID decoding on frozen causal observations."""
import common127 as c
import numpy as np,torch,json,copy,time
from model95 import load
from decoder96 import Decoder,export
def main():
 p=c.verify();assert not (c.OUT/'replay_started.json').exists();assert (c.OUT/'training_complete.json').exists();c.save(c.OUT/'replay_started.json',dict(GT_runtime=False));torch.set_num_threads(1);torch.set_num_interop_threads(1)
 arms=['V95','retention_2s','copy_init','e010','e020','e030','best_loss'];methods=[f'{a}_s{s}' for a in arms for s in p['seeds']];files=[];checks=[];layout={};clock=time.perf_counter()
 for seq in p['scenes']:
  N=p['train_end'][seq];layout[seq]=dict(validation_frames=N,first_original_frame=1);nets={s:load(next(r['path'] for r in p['models'] if r['seed']==s and r['scene']==seq))[0] for s in p['seeds']};biases={s:p['biases'][str(s)] for s in p['seeds']};decs={}
  for arm in arms:
   mm=copy.deepcopy(nets) if arm=='copy_init' else nets if arm in ['V95','retention_2s'] else {s:load(c.OUT/'models'/f's{s}'/seq/f'{arm}.pt')[0] for s in p['seeds']};decs[arm]=Decoder(mm,biases)
  rows={m:[] for m in methods};geometry=0
  for fr in c.records(seq):
   if fr['frame']>N:break
   for arm,dec in decs.items():
    result=dec.apply(fr['frame'],fr['outputs'],fr['stock' if arm=='V95' else 'extended'])
    for s,raw in result.items():rows[f'{arm}_s{s}'].extend(export(raw));geometry+=1
  exact=0
  for method,rr in rows.items():
   files.append(c.put('train',method,seq,rr))
   arm,seed=method.rsplit('_s',1)
   if arm in ['V95','retention_2s','copy_init']:
    refarm='control' if arm=='V95' else 'retention_2s_only';path=c.reference.OUT/'tracking/train/MOT17/trackers'/f'{refarm}_s{seed}'/'data'/f'{seq}.txt';ref=np.loadtxt(path,delimiter=',',ndmin=2);assert np.array_equal(ref,np.array(rr)),(seq,method,'control differs');exact+=1
  for arm,dec in decs.items():c.save(c.OUT/'actions'/arm/f'{seq}.json',dict(actions=dec.actions,collisions=dec.collisions,decisions=dec.decisions))
  checks.append(dict(scene=seq,frames=N,reference_control_arrays_exact=exact,geometry_checks=geometry));print('REPLAY',checks[-1],flush=True)
 c.save(c.OUT/'layout_train.json',layout);c.save(c.OUT/'methods.json',methods);c.save(c.OUT/'prediction_lock.json',dict(files=files,checks=checks,seconds=time.perf_counter()-clock,GT_runtime=False));c.verify()
if __name__=='__main__':main()
