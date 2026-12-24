import common138 as c
import json,csv,torch,numpy as np
from model137 import load
from model129 import Adapter,load as loadwarm
from model95 import load as loadbase
from decoder96 import Decoder,export
from adapter138 import GuardAdapter,DiagnosticAdapter
def main():
 p=c.verify();assert not (c.OUT/'replay_started.json').exists()
 for f,h in p['input_hashes'].items():assert c.sha(f)==h
 for r in p['trained_models']+p['models']+p['warmstarts']:assert c.sha(r['path'])==r['sha256']
 c.save(c.OUT/'replay_started.json',dict(GT_runtime=False,training=False));torch.set_num_threads(1);files=[];checks=[];events=[];traces=[];layout={};methods=[f'{a}_s{s}' for a in p['modes'] for s in p['seeds']]+[f'{a}_s{p["seed2"]}' for a in p['diagnostics']]
 for seq in p['scenes']:
  N=p['train_end'][seq];layout[seq]=dict(validation_frames=N,first_original_frame=1);base={s:loadbase(next(x['path'] for x in p['models'] if x['seed']==s and x['scene']==seq))[0] for s in p['seeds']};warm={s:loadwarm(next(x['path'] for x in p['warmstarts'] if x['seed']==s and x['scene']==seq))[0] for s in p['seeds']};frozen={s:load(next(x['path'] for x in p['trained_models'] if x['seed']==s and x['scene']==seq))[0] for s in p['seeds']};ad={'V129':{s:Adapter(base[s],warm[s],1.) for s in p['seeds']},'V137_frozen':{s:Adapter(base[s],frozen[s],1.) for s in p['seeds']},'no_match_guard':{s:GuardAdapter(base[s],frozen[s],p['biases'][str(s)]) for s in p['seeds']}}
  keymap={'diag_skip283':{(283,64,57)},'diag_skip28661':{(286,67,61)},'diag_skip_both':{(283,64,57),(286,67,61)}}
  for mode,keys in keymap.items():s=p['seed2'];ad[mode]={s:DiagnosticAdapter(Adapter(base[s],frozen[s],1.),keys if seq=='MOT17-05-FRCNN' else set())}
  dec={a:Decoder(models,{s:p['biases'][str(s)] for s in models}) for a,models in ad.items()};rows={(a,s):[] for a,models in ad.items() for s in models}
  for fr in c.data.records(seq):
   f=fr['frame']
   if f>N:break
   for mode,d in dec.items():
    for m in ad[mode].values():m.bind(fr['extended'])
    if seq=='MOT17-05-FRCNN' and f in [283,286]:
     s=p['seed2'];al=d.aliases[s]
     for q in fr['extended']:
      if (f,q['new_ID']) not in [(283,64),(286,67)]:continue
      for cand in q['candidates']:
       if cand['old_ID'] not in [57,61]:continue
       old=cand['old_ID'];allowed=cand['allowed'] and q['new_ID'] not in al and q['new_ID'] not in al.values() and old not in al and old not in al.values();traces.append(dict(mode=mode,scene=seq,seed=s,frame=f,new_ID=q['new_ID'],old_ID=old,structural_allowed=cand['allowed'],decoder_allowed_before_guard=allowed,source_is_alias=old in al,source_is_used_source=old in al.values(),alias_map=dict(al)))
    for seed,out in d.apply(f,fr['outputs'],fr['extended']).items():rows[mode,seed].extend(export(out))
  for (mode,s),rr in rows.items():
   path=c.OUT/'tracking/train/MOT17/trackers'/f'{mode}_s{s}'/'data'/f'{seq}.txt';path.parent.mkdir(exist_ok=True,parents=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   h=c.sha(path);files.append(dict(path=str(path),sha256=h));c.save(path.with_suffix('.json'),dict(prediction_sha256=h,GT_runtime=False))
   if mode in ['V129','V137_frozen']:
    ref='V129' if mode=='V129' else 'frozen_person';source=c.parent.OUT/'tracking/final/MOT17/trackers'/f'{ref}_s{s}'/'data'/f'{seq}.txt';assert np.array_equal(np.array(rr),np.loadtxt(source,delimiter=',',ndmin=2))
  for mode,d in dec.items():c.save(c.OUT/'actions'/mode/f'{seq}.json',dict(actions=d.actions,collisions=d.collisions,decisions=d.decisions))
  for s,m in ad['no_match_guard'].items():events.extend(dict(scene=seq,seed=s,**r) for r in m.events)
  checks.append(dict(scene=seq,frames=N,factual_reference_arrays_exact=6,boxes_scores_preserved=True));print('REPLAY',seq,N,'factual arrays exact6',flush=True)
 c.write(c.OUT/'guard_candidate_events.csv',events);c.save(c.OUT/'alias_causal_traces.json',traces);c.save(c.OUT/'layout.json',layout);c.save(c.OUT/'methods.json',methods);c.save(c.OUT/'prediction_lock.json',dict(files=files,model_hashes=p['trained_models']+p['warmstarts']+p['models'],checks=checks,GT_runtime=False,no_training=True,before_metrics=True))
if __name__=='__main__':main()

