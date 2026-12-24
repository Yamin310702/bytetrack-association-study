"""Frozen risk corrections with original online alias assignment and collision guards."""
import common129 as c
import json,csv,time
import numpy as np,torch
from model95 import load as loadbase
from model129 import load,Adapter
from decoder96 import Decoder,export
def main():
 p=c.verify();assert not (c.OUT/'replay_started.json').exists();assert (c.OUT/'training_complete.json').exists();c.save(c.OUT/'replay_started.json',dict(GT_runtime=False));torch.set_num_threads(1);torch.set_num_interop_threads(1)
 arms=['V95','retention_2s','V127','zero']+list(p['strengths']);methods=[f'{a}_s{s}' for a in arms for s in p['seeds']];files=[];checks=[];layout={};clock=time.perf_counter()
 for seq in p['scenes']:
  N=p['train_end'][seq];layout[seq]=dict(validation_frames=N,first_original_frame=1);teacher={s:loadbase(next(r['path'] for r in p['original_V95_models'] if r['seed']==s and r['scene']==seq))[0] for s in p['seeds']};base={s:loadbase(next(r['path'] for r in p['models'] if r['seed']==s and r['scene']==seq))[0] for s in p['seeds']};risk={s:load(c.OUT/'models'/f's{s}'/f'{seq}.pt')[0] for s in p['seeds']};bias={s:p['biases'][str(s)] for s in p['seeds']};adapters={a:{s:Adapter(base[s],risk[s],0 if a=='zero' else p['strengths'][a]) for s in p['seeds']} for a in ['zero']+list(p['strengths'])};decs={a:Decoder(teacher if a in ['V95','retention_2s'] else base if a=='V127' else adapters[a],bias) for a in arms};rows={m:[] for m in methods};geometry=0
  for fr in c.records(seq):
   if fr['frame']>N:break
   for arm,dec in decs.items():
    qs=fr['stock' if arm=='V95' else 'extended']
    if arm in adapters:
     for m in adapters[arm].values():m.bind(qs)
    result=dec.apply(fr['frame'],fr['outputs'],qs)
    for s,raw in result.items():rows[f'{arm}_s{s}'].extend(export(raw));geometry+=1
  exact=0
  for method,rr in rows.items():
   path=c.OUT/'tracking/train/MOT17/trackers'/method/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),GT_runtime=False,raw_box_set_preserved=True));files.append(dict(path=str(path),sha256=c.sha(path)));arm,s=method.rsplit('_s',1)
   if arm in ['V95','retention_2s','V127','zero']:
    refarm='e030' if arm in ['V127','zero'] else arm;ref=np.loadtxt(c.parent.OUT/'tracking/train/MOT17/trackers'/f'{refarm}_s{s}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);assert np.array_equal(np.array(rr),ref),(method,seq);exact+=1
  for arm,dec in decs.items():c.save(c.OUT/'actions'/arm/f'{seq}.json',dict(actions=dec.actions,collisions=dec.collisions,decisions=dec.decisions))
  checks.append(dict(scene=seq,frames=N,control_arrays_exact=exact,geometry_preservation_checks=geometry));print('REPLAY',checks[-1],flush=True)
 c.save(c.OUT/'layout.json',layout);c.save(c.OUT/'methods.json',methods);c.save(c.OUT/'prediction_lock.json',dict(files=files,checks=checks,GT_runtime=False,seconds=time.perf_counter()-clock));c.verify()
if __name__=='__main__':main()
