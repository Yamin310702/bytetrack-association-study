import common139 as c
import torch,json,pickle
from model137 import load
from model95 import load as loadbase
from decoder96 import Decoder
from adapter139 import SelectiveAdapter
def main():
 p=c.verify();assert not (c.OUT/'feature_lock.json').exists();assert not (c.OUT/'collection_started.json').exists()
 for f,h in p['input_hashes'].items():assert c.sha(f)==h
 c.save(c.OUT/'collection_started.json',dict(GT_free=True));torch.set_num_threads(1);files=[]
 for seed in p['seeds']:
  for held in p['scenes']:
   base,_=loadbase(next(r['path'] for r in p['models'] if r['seed']==seed and r['scene']==held));frozen,_=load(next(r['path'] for r in p['trained_models'] if r['seed']==seed and r['scene']==held));rows=[];fit_scenes=[]
   for inp in p['inputs']:
    seq=inp['scene']
    if seq==held:continue
    fit_scenes.append(seq);ad=SelectiveAdapter(base,frozen,p['biases'][str(seed)]);dec=Decoder({seed:ad},{seed:p['biases'][str(seed)]})
    for fr in c.data.records(seq):
     ad.bind_frame(fr,dec.aliases[seed])
     for r in ad.prepared:
      q=r['q']
      for j,cand in enumerate(q['candidates']):
       if r['E'][j]:rows.append(dict(scene=seq,frame=q['frame'],new_ID=q['new_ID'],old_ID=cand['old_ID'],case=f'{seq}:{q["frame"]}:{q["new_ID"]}',features=r['features'][j].copy(),A0=float(r['A0'][j]),Af=float(r['Af'][j]),actual_scope=bool(r['A0'][j]<=0 and r['Af'][j]>0)))
     dec.apply(fr['frame'],fr['outputs'],fr['extended'])
   assert held not in fit_scenes;path=c.OUT/'raw_features'/f's{seed}_{held}.pkl';path.parent.mkdir(exist_ok=True,parents=True)
   with path.open('wb') as h:pickle.dump(rows,h,protocol=5)
   files.append(dict(seed=seed,held_scene=held,fit_scenes=fit_scenes,path=str(path),sha256=c.sha(path),eligible_edges=len(rows)));print('COLLECT',seed,held,len(rows),'eligible TRAIN edges',flush=True)
 c.save(c.OUT/'feature_lock.json',dict(files=files,GT_free_features=True,whole_held_video_excluded=True,before_label_join=True))
if __name__=='__main__':main()

