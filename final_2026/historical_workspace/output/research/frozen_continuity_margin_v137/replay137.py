import common137 as c
import json,csv,sys,shutil,numpy as np,torch
from model137 import load
from model129 import load as loadwarm,Adapter
from model95 import load as loadbase
from decoder96 import Decoder,export
def main(phase):
 p=c.verify();assert phase in ['stage2','final'];assert not (c.OUT/f'{phase}_prediction_lock.json').exists();step='step1' if phase=='stage2' else 'step3';training=json.loads((c.OUT/f'{step}_training_complete.json').read_text());torch.set_num_threads(1);new=['frozen_person'] if phase=='stage2' else ['continuity_refit','margin_protected'];allmodes=list(p['references'])+(['frozen_person'] if phase=='final' else [])+new;methods=[f'{a}_s{s}' for a in allmodes for s in p['seeds']];files=[];checks=[];layout={}
 for seq in p['scenes']:
  N=p['train_end'][seq];layout[seq]=dict(validation_frames=N,first_original_frame=1);base={s:loadbase(next(x['path'] for x in p['models'] if x['seed']==s and x['scene']==seq))[0] for s in p['seeds']};warm={s:loadwarm(next(x['path'] for x in p['warmstarts'] if x['seed']==s and x['scene']==seq))[0] for s in p['seeds']};ad={a:{s:Adapter(base[s],warm[s] if a=='copyinit' else load(c.OUT/'models'/a/f's{s}'/f'{seq}.pt')[0],1.) for s in p['seeds']} for a in ['copyinit']+new};dec={a:Decoder(ad[a],{s:p['biases'][str(s)] for s in p['seeds']}) for a in ad};rows={(a,s):[] for a in ad for s in p['seeds']}
  for fr in c.data.records(seq):
   if fr['frame']>N:break
   for a,d in dec.items():
    for m in ad[a].values():m.bind(fr['extended'])
    for seed,out in d.apply(fr['frame'],fr['outputs'],fr['extended']).items():rows[a,seed].extend(export(out))
  for s in p['seeds']:
   ref=c.parent.OUT/'tracking/train/MOT17/trackers'/f'V129_s{s}'/'data'/f'{seq}.txt';assert np.array_equal(np.array(rows['copyinit',s]),np.loadtxt(ref,delimiter=',',ndmin=2))
  for (mode,s),rr in rows.items():
   if mode=='copyinit':continue
   path=c.OUT/'tracking'/phase/'MOT17/trackers'/f'{mode}_s{s}'/'data'/f'{seq}.txt';path.parent.mkdir(exist_ok=True,parents=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   h=c.sha(path);c.save(path.with_suffix('.json'),dict(prediction_sha256=h,GT_runtime=False));files.append(dict(path=str(path),sha256=h))
  copies=dict(p['references'])
  if phase=='final':copies['frozen_person']='frozen_person'
  for mode,old in copies.items():
   for s in p['seeds']:
    source=(c.OUT/'tracking/stage2' if mode=='frozen_person' else c.parent.OUT/'tracking/train')/'MOT17/trackers'/f'{old}_s{s}'/'data'/f'{seq}.txt'
    if mode!='frozen_person':assert c.sha(source)==p['input_hashes'][str(source)]
    else:
     oldlock=json.loads((c.OUT/'stage2_prediction_lock.json').read_text());assert c.sha(source)==next(r['sha256'] for r in oldlock['files'] if r['path']==str(source))
    path=c.OUT/'tracking'/phase/'MOT17/trackers'/f'{mode}_s{s}'/'data'/f'{seq}.txt';path.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(source,path);h=c.sha(path);assert h==c.sha(source);c.save(path.with_suffix('.json'),dict(prediction_sha256=h,GT_runtime=False));files.append(dict(path=str(path),sha256=h))
  for mode,d in dec.items():c.save(c.OUT/'actions'/phase/mode/f'{seq}.json',dict(actions=d.actions,collisions=d.collisions,decisions=d.decisions))
  checks.append(dict(scene=seq,frames=N,V129_control_arrays_exact=3,boxes_scores_preserved=True));print('REPLAY',phase,seq,'frames',N,flush=True)
 modelchecks=training['checks']+(json.loads((c.OUT/'step1_training_complete.json').read_text())['checks'] if phase=='final' else []);c.save(c.OUT/f'{phase}_methods.json',methods);c.save(c.OUT/f'{phase}_layout.json',layout);c.save(c.OUT/f'{phase}_prediction_lock.json',dict(files=files,models=[dict(path=r['model'],sha256=r['sha256']) for r in modelchecks],checks=checks,GT_runtime=False,before_GT_metrics=True))
if __name__=='__main__':main(sys.argv[1])

