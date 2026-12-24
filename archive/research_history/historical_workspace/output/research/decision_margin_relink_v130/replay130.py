import common130 as c
import numpy as np,torch,json,csv,time,copy
from model129 import load,Adapter
from model95 import load as loadbase
from decoder96 import Decoder,export
def main():
 p=c.verify();assert not (c.OUT/'replay_started.json').exists();assert (c.OUT/'training_complete.json').exists();c.save(c.OUT/'replay_started.json',dict(GT_runtime=False));torch.set_num_threads(1);torch.set_num_interop_threads(1);arms=['V95','V127','V129','copyinit']+p['modes'];methods=[f'{a}_s{s}' for a in arms for s in p['seeds']];files=[];checks=[];layout={};start=time.perf_counter()
 for seq in p['scenes']:
  N=p['train_end'][seq];layout[seq]=dict(validation_frames=N,first_original_frame=1);v95={s:loadbase(next(r['path'] for r in p['original_V95_models'] if r['seed']==s and r['scene']==seq))[0] for s in p['seeds']};base={s:loadbase(next(r['path'] for r in p['models'] if r['seed']==s and r['scene']==seq))[0] for s in p['seeds']};risk={s:load(next(r['path'] for r in p['warmstarts'] if r['seed']==s and r['scene']==seq))[0] for s in p['seeds']};adapt={}
  for arm in ['V129','copyinit']+p['modes']:
   adapt[arm]={s:Adapter(base[s],copy.deepcopy(risk[s]) if arm=='copyinit' else risk[s] if arm=='V129' else load(c.OUT/'models'/arm/f's{s}'/f'{seq}.pt')[0],1.) for s in p['seeds']}
  decs={a:Decoder(v95 if a=='V95' else base if a=='V127' else adapt[a],{s:p['biases'][str(s)] for s in p['seeds']}) for a in arms};rows={m:[] for m in methods};geometry=0
  for fr in c.prior.records(seq):
   if fr['frame']>N:break
   for arm,dec in decs.items():
    qs=fr['stock' if arm=='V95' else 'extended']
    if arm in adapt:
     for a in adapt[arm].values():a.bind(qs)
    for s,out in dec.apply(fr['frame'],fr['outputs'],qs).items():rows[f'{arm}_s{s}'].extend(export(out));geometry+=1
  exact=0
  for method,rr in rows.items():
   f=c.OUT/'tracking/train/MOT17/trackers'/method/'data'/f'{seq}.txt';f.parent.mkdir(parents=True,exist_ok=True)
   with f.open('w',newline='') as h:csv.writer(h).writerows(rr)
   c.save(f.with_suffix('.json'),dict(prediction_sha256=c.sha(f),GT_runtime=False));files.append(dict(path=str(f),sha256=c.sha(f)));arm,s=method.rsplit('_s',1)
   if arm in ['V95','V127','V129','copyinit']:
    ref='safe100' if arm in ['V129','copyinit'] else arm;old=np.loadtxt(c.prior.OUT/'tracking/train/MOT17/trackers'/f'{ref}_s{s}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);assert np.array_equal(np.array(rr),old),(method,seq);exact+=1
  for arm,dec in decs.items():c.save(c.OUT/'actions'/arm/f'{seq}.json',dict(actions=dec.actions,collisions=dec.collisions,decisions=dec.decisions))
  checks.append(dict(scene=seq,frames=N,control_arrays_exact=exact,geometry_checks=geometry));print('REPLAY',checks[-1],flush=True)
 c.save(c.OUT/'methods.json',methods);c.save(c.OUT/'layout.json',layout);c.save(c.OUT/'prediction_lock.json',dict(files=files,checks=checks,GT_runtime=False,seconds=time.perf_counter()-start));c.verify()
if __name__=='__main__':main()
