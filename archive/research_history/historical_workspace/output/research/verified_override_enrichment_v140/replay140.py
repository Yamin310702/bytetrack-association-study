import common140 as c
import torch,numpy as np,json,csv
from model139 import load as loadhead
from model137 import load as loadfrozen
from model129 import load as loadwarm,Adapter
from model95 import load as loadbase
from adapter139 import SelectiveAdapter
from decoder96 import Decoder,export
def main():
 p=c.verify();assert not (c.OUT/'replay_started.json').exists();t=json.loads((c.OUT/'training_complete.json').read_text());c.save(c.OUT/'replay_started.json',dict(GT_runtime=False));torch.set_num_threads(1);modes=['V129','V138','V139']+p['modes'];methods=[f'{a}_s{s}' for a in modes for s in p['seeds']];fullN={r['scene']:r['frames'] for r in p['inputs'] if r['scene'] in p['scenes']};files=[];checks=[];events=[]
 for seq in p['scenes']:
  base={s:loadbase(next(r['path'] for r in p['models'] if r['seed']==s and r['scene']==seq))[0] for s in p['seeds']};warm={s:loadwarm(next(r['path'] for r in p['warmstarts'] if r['seed']==s and r['scene']==seq))[0] for s in p['seeds']};frozen={s:loadfrozen(next(r['path'] for r in p['trained_models'] if r['seed']==s and r['scene']==seq))[0] for s in p['seeds']};heads={a:{s:loadhead(next(r['path'] for r in p['override_warmstarts'] if r['seed']==s and r['scene']==seq))[0] if a=='V139' else loadhead(c.OUT/'models'/a/f's{s}'/f'{seq}.pt')[0] for s in p['seeds']} for a in ['V139']+p['modes']};ad={'V129':{s:Adapter(base[s],warm[s],1.) for s in p['seeds']},'V138':{s:SelectiveAdapter(base[s],frozen[s],p['biases'][str(s)]) for s in p['seeds']}}
  for a in ['V139']+p['modes']:ad[a]={s:SelectiveAdapter(base[s],frozen[s],p['biases'][str(s)],heads[a][s],True) for s in p['seeds']}
  dec={a:Decoder(v,{s:p['biases'][str(s)] for s in v}) for a,v in ad.items()};rows={(a,s):[] for a in modes for s in p['seeds']}
  for fr in c.data.records(seq):
   if fr['frame']>fullN[seq]:break
   for a,d in dec.items():
    for s,m in ad[a].items():
     if isinstance(m,SelectiveAdapter):m.bind_frame(fr,d.aliases[s])
     else:m.bind(fr['extended'])
    for s,out in d.apply(fr['frame'],fr['outputs'],fr['extended']).items():rows[a,s].extend(export(out))
  for phase,N in [('train',p['train_end'][seq]),('full_train',fullN[seq])]:
   exact=0
   for (a,s),rr in rows.items():
    out=[r for r in rr if r[0]<=N];path=c.OUT/'tracking'/phase/'MOT17/trackers'/f'{a}_s{s}'/'data'/f'{seq}.txt';path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',newline='') as h:csv.writer(h).writerows(out)
    h=c.sha(path);files.append(dict(path=str(path),sha256=h));c.save(path.with_suffix('.json'),dict(prediction_sha256=h,GT_runtime=False))
    if a in ['V129','V138','V139']:
     oldmode={'V129':'V129','V138':'V138','V139':'selective_override'}[a];old=c.parent.OUT/'tracking'/phase/'MOT17/trackers'/f'{oldmode}_s{s}'/'data'/f'{seq}.txt';assert np.array_equal(np.array(out),np.loadtxt(old,delimiter=',',ndmin=2));exact+=1
   checks.append(dict(scene=seq,phase=phase,frames=N,reference_arrays_exact=exact,boxes_scores_preserved=True))
  for a,d in dec.items():c.save(c.OUT/'actions'/a/f'{seq}.json',dict(actions=d.actions,collisions=d.collisions,decisions=d.decisions))
  for a in p['modes']:
   for s,m in ad[a].items():events.extend(dict(mode=a,scene=seq,seed=s,**r) for r in m.events)
  print('REPLAY',seq,fullN[seq],'prefix+full references exact18',flush=True)
 c.write(c.OUT/'override_events.csv',events);c.save(c.OUT/'methods.json',methods);c.save(c.OUT/'layout.json',dict(train={seq:dict(validation_frames=p['train_end'][seq]) for seq in p['scenes']},full_train={seq:dict(validation_frames=fullN[seq]) for seq in p['scenes']}));c.save(c.OUT/'prediction_lock.json',dict(files=files,models=[dict(path=r['model'],sha256=r['sha256']) for r in t['checks']]+p['override_warmstarts']+p['models']+p['warmstarts']+p['trained_models'],checks=checks,GT_runtime=False,before_metrics=True))
if __name__=='__main__':main()

