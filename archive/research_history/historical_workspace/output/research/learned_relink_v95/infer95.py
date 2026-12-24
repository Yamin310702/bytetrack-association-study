"""Streaming relink inference with a separate no-match score. No GT access."""
import common95 as c
import numpy as np,torch,json,csv,collections
from features95 import Stream
from model95 import load
from features import assign

def main(phase):
 p=c.verify();spec=json.loads((c.OUT/'train_plan.json').read_text());models={};arms={'V82':(None,None)};lock=json.loads((c.OUT/'model_lock.json').read_text())
 for r in lock['full']+lock['OOF']:assert c.sha(r['path'])==r['sha256']
 if phase=='oof_train':
  for seed in spec['seeds']:
   for b in spec['bias_grid']:arms[f'NN_s{seed}_b{b}']=(seed,float(b))
 else:
  selection=json.loads((c.OUT/'selection.json').read_text());assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256']
  for seed in spec['seeds']:arms[f'NN_raw_s{seed}']=(seed,0.);arms[f'NN_safe_s{seed}']=(seed,selection[str(seed)]['bias'])
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);checks=[];actions=[];decisions=[];collisions=[];layouts={};manifest=[]
 for inp in c.inputs():
  seq=inp['sequence'];limit=p['train_end'][seq] if phase=='oof_train' else p['prefix_end'][seq];first=1 if phase=='oof_train' else p['train_end'][seq]+1;layouts[seq]=dict(validation_frames=limit-first+1,first_original_frame=first);frames,stages,off,dd,vv=c.load_scene(seq,limit);stream=Stream(inp['info']['fps']);rows={m:[] for m in arms};aliases={m:{} for m in arms};local_actions=collections.Counter()
  for seed in spec['seeds']:
   path=c.OUT/'models'/f's{seed}'/'oof'/f'{seq}.pt' if phase=='oof_train' else c.OUT/'models'/f's{seed}'/'full.pt';models[seed]=load(path)[0]
  for f in range(1,limit+1):
   fr=frames[f];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];queries=stream.queries(fr,stages.get(f),d,v);raw=np.asarray(fr['outputs']).reshape(-1,7);active={int(r[1]) for r in raw};predictions={}
   for seed,m in models.items():
    zz=[]
    for q in queries:
     with torch.inference_mode():score,no=m(torch.tensor(q['pair'])[None],torch.tensor(q['query'])[None])
     zz.append((score.numpy()[0],float(no[0])))
    predictions[seed]=zz
   for name,(seed,bias) in arms.items():
    al=aliases[name];chosen=[]
    if seed is not None and bias is not None and queries:
     sources=sorted({r['old_ID'] for q in queries for r in q['candidates']});reward=np.zeros((len(queries),len(sources)));allowed=np.zeros_like(reward,bool)
     for i,q in enumerate(queries):
      score,no=predictions[seed][i]
      for j,r in enumerate(q['candidates']):
       old=r['old_ID'];col=sources.index(old);eligible=r['allowed'] and q['new_ID'] not in al and q['new_ID'] not in al.values() and old not in al and old not in al.values();allowed[i,col]=eligible;reward[i,col]=float(score[j])-no-bias
      if f>=first:decisions.append(dict(method=name,scene=seq,frame=f,new_ID=q['new_ID'],no_match=no,bias=bias,eligible_count=int(allowed[i].sum()),max_advantage=float(reward[i,allowed[i]].max()) if allowed[i].any() else None))
     for i,j in assign(reward,allowed):
      q=queries[i];old=sources[j];new=q['new_ID'];al[new]=old;local_actions[name]+=1;rec=dict(method=name,scene=seq,frame=f,new_ID=new,old_ID=old,advantage=float(reward[i,j]),bias=bias);actions.append(rec);chosen.append(rec)
    groups=collections.defaultdict(list)
    for tid in active:groups[al.get(tid,tid)].append(tid)
    for canonical,tids in groups.items():
     if len(tids)>1:
      for tid in tids:
       if tid in al:collisions.append(dict(method=name,scene=seq,frame=f,new_ID=tid,old_ID=al.pop(tid)))
    out=raw.copy()
    for r in out:r[1]=al.get(int(r[1]),int(r[1]))
    assert len({int(r[1]) for r in out})==len(out) and np.array_equal(out[:,[0,2,3,4,5,6]],raw[:,[0,2,3,4,5,6]])
    if f>=first:
     for ff,tid,l,t,right,b,score in out:rows[name].append([int(ff)-first+1,int(tid),l,t,right-l,b-t,score,-1,-1,-1])
   stream.step(fr['events'],d,v)
  for name,rr in rows.items():
   path=c.OUT/'tracking'/phase/'MOT17/trackers'/name/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as fh:csv.writer(fh).writerows(rr)
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),GT_runtime=False,all_boxes_preserved=True));manifest.append(dict(method=name,scene=seq,path=str(path),sha256=c.sha(path)));checks.append(dict(method=name,scene=seq,all_boxes_preserved=True,no_duplicate_ID=True,actions_in_full_processed_prefix=local_actions[name]))
   if name=='V82' and phase=='internal':
    old=np.loadtxt(c.a.a.OUT/'tracking/internal/MOT17/trackers/V82/data'/f'{seq}.txt',delimiter=',',ndmin=2);now=np.asarray(rr);assert now.shape==old.shape and now.tobytes()==old.tobytes()
  print('RELINK',phase,seq,dict(local_actions),flush=True)
 for n,r in [('checks',checks),('actions',actions),('decisions',decisions),('collisions',collisions),('layout',layouts),('prediction_lock',manifest)]:c.save(c.OUT/f'{phase}_{n}.json',r)
 c.save(c.OUT/f'{phase}_methods.json',list(arms));c.verify()
if __name__=='__main__':
 import argparse
 q=argparse.ArgumentParser();q.add_argument('--phase',choices=['oof_train','internal'],required=True);main(q.parse_args().phase)
