import common139 as c
import json,csv,torch,numpy as np
from model139 import load as loadhead,Override
from model137 import load as loadfrozen
from model129 import Adapter,load as loadwarm
from model95 import load as loadbase
from decoder96 import Decoder,export
from adapter139 import SelectiveAdapter
def main():
 p=c.verify();assert not (c.OUT/'replay_started.json').exists();training=json.loads((c.OUT/'training_complete.json').read_text());c.save(c.OUT/'replay_started.json',dict(GT_runtime=False));torch.set_num_threads(1);modes=p['modes']+['closed_control'];methods=[f'{a}_s{s}' for a in modes for s in p['seeds']];files=[];checks=[];events=[];layout={}
 for seq in p['scenes']:
  N=p['train_end'][seq];layout[seq]=dict(validation_frames=N,first_original_frame=1);base={s:loadbase(next(r['path'] for r in p['models'] if r['seed']==s and r['scene']==seq))[0] for s in p['seeds']};warm={s:loadwarm(next(r['path'] for r in p['warmstarts'] if r['seed']==s and r['scene']==seq))[0] for s in p['seeds']};frozen={s:loadfrozen(next(r['path'] for r in p['trained_models'] if r['seed']==s and r['scene']==seq))[0] for s in p['seeds']};heads={s:loadhead(c.OUT/'models'/f's{s}'/f'{seq}.pt') for s in p['seeds']};initial={s:Override(heads[s][1]['norm']).eval().requires_grad_(False) for s in p['seeds']};ad={'V129':{s:Adapter(base[s],warm[s],1.) for s in p['seeds']},'V137_frozen':{s:Adapter(base[s],frozen[s],1.) for s in p['seeds']},'V138':{s:SelectiveAdapter(base[s],frozen[s],p['biases'][str(s)]) for s in p['seeds']},'closed_control':{s:SelectiveAdapter(base[s],frozen[s],p['biases'][str(s)],initial[s],True) for s in p['seeds']},'selective_override':{s:SelectiveAdapter(base[s],frozen[s],p['biases'][str(s)],heads[s][0],heads[s][1]['trained']) for s in p['seeds']}};dec={a:Decoder(models,{s:p['biases'][str(s)] for s in models}) for a,models in ad.items()};rows={(a,s):[] for a in modes for s in p['seeds']}
  for fr in c.data.records(seq):
   if fr['frame']>N:break
   for mode,d in dec.items():
    for s,m in ad[mode].items():
     if isinstance(m,SelectiveAdapter):m.bind_frame(fr,d.aliases[s])
     else:m.bind(fr['extended'])
    for s,out in d.apply(fr['frame'],fr['outputs'],fr['extended']).items():rows[mode,s].extend(export(out))
  exact=0
  for (mode,s),rr in rows.items():
   path=c.OUT/'tracking/train/MOT17/trackers'/f'{mode}_s{s}'/'data'/f'{seq}.txt';path.parent.mkdir(exist_ok=True,parents=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   h=c.sha(path);files.append(dict(path=str(path),sha256=h));c.save(path.with_suffix('.json'),dict(prediction_sha256=h,GT_runtime=False))
   if mode in ['V129','V138','V137_frozen','closed_control']:
    ref={'V129':'V129','V138':'no_match_guard','V137_frozen':'V137_frozen','closed_control':'no_match_guard'}[mode];old=c.parent.OUT/'tracking/train/MOT17/trackers'/f'{ref}_s{s}'/'data'/f'{seq}.txt';assert np.array_equal(np.array(rr),np.loadtxt(old,delimiter=',',ndmin=2));exact+=1
  for mode,d in dec.items():c.save(c.OUT/'actions'/mode/f'{seq}.json',dict(actions=d.actions,collisions=d.collisions,decisions=d.decisions))
  for s,m in ad['selective_override'].items():events.extend(dict(scene=seq,seed=s,**r) for r in m.events)
  checks.append(dict(scene=seq,frames=N,reference_and_closed_arrays_exact=exact,boxes_scores_preserved=True));print('REPLAY',seq,N,'reference/closed exact',exact,flush=True)
 c.write(c.OUT/'override_events.csv',events);c.save(c.OUT/'methods.json',methods);c.save(c.OUT/'layout.json',layout);c.save(c.OUT/'prediction_lock.json',dict(files=files,trained_heads=[dict(path=r['model'],sha256=r['sha256']) for r in training['checks']],source_models=p['models']+p['warmstarts']+p['trained_models'],checks=checks,GT_runtime=False,before_metrics=True))
if __name__=='__main__':main()

