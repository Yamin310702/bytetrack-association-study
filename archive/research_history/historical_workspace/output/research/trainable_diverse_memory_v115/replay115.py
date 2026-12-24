import common115 as c
import json,csv,time,numpy as np,torch,collections
from features96 import Stream
from decoder96 import Decoder,export
from model95 import load as teacherload
from model115 import load
from bank114 import Bank
from runtime115 import Adapter,enrich
sizes=c.module('sizes115',c.ROOT/'final_three_tracker_comparison_v113/replay113.py').retained_bytes

def main(phase):
 p=c.verify();lock=json.loads((c.OUT/'model_lock.json').read_text());assert all(c.sha(r['path'])==r['sha256'] for r in lock['files']);assert not (c.OUT/f'{phase}_started.json').exists();selection=None
 if phase=='external':selection=json.loads((c.OUT/'selection.json').read_text());assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256']
 c.save(c.OUT/f'{phase}_started.json',dict(model_lock_sha256=c.sha(c.OUT/'model_lock.json'),selection_sha256=c.sha(c.OUT/'selection.json') if selection else None,GT_runtime=False));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);files=[];checks=[];layout={};allactions=[];timings=[];memories=[];policyinfo={}
 for seq in p['selection_scenes'] if phase=='train' else p['comparison_scenes']:
  fps,N,off,dd,vv,frames=c.reference.scene('train' if phase=='train' else 'external',seq);models={(mode,s):load(next(r['path'] for r in lock['files'] if r['mode']==mode and r['seed']==s and r['held_scene']==(seq if phase=='train' else None)))[0] for mode in p['modes'] for s in p['seeds']};initial={(mode,s):{k:v.clone() for k,v in m.state_dict().items()} for (mode,s),m in models.items()};teachers={s:teacherload(next(r['path'] for r in p['models'] if r['seed']==s and r['scene']==(seq if phase=='train' else None)))[0] for s in p['seeds']};stream=Stream(fps);bank=Bank(fps,capacity=8,overlap_limit=.3);adapters={};decs={};specs={}
  for s in p['seeds']:decs[f'V95_s{s}']=Decoder({s:teachers[s]},{s:p['biases'][str(s)]});specs[f'V95_s{s}']=dict(seed=s,mode='baseline',strength=0)
  for mode in p['modes']:
   for s in p['seeds']:
    strengths=[0,.25,.5,1.] if phase=='train' else [1.]
    if phase=='external' and selection['enabled'] and selection['mode']==mode:strengths=sorted(set(strengths+[selection['strength']]))
    for strength in strengths:
     name=f'{mode}_s{s}_a{int(strength*100):03d}';adapter=Adapter(models[mode,s],strength);adapters[name]=adapter;decs[name]=Decoder({s:adapter},{s:p['biases'][str(s)]});specs[name]=dict(seed=s,mode=mode,strength=strength)
  rows={'V82':[]}|{k:[] for k in decs};retainedmethods=['V82']+[k for k in decs if not(k.startswith(('clean','corrupt')) and specs[k]['strength']==0)]
  for fr,hi in frames:
   f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];raw=np.asarray(fr['outputs']).reshape(-1,7);t=time.perf_counter_ns();queries=stream.queries(fr,hi,d,v);queryms=(time.perf_counter_ns()-t)/1e6;t=time.perf_counter_ns();context=enrich(queries,stream,bank,d,v,f);buildms=(time.perf_counter_ns()-t)/1e6;order=list(decs);z=f%len(order);order=order[z:]+order[:z];dt={}
   for name in order:
    dec=decs[name];sp=specs[name];s=sp['seed']
    if name in adapters:adapters[name].bind(context)
    before=len(dec.actions);t=time.perf_counter_ns();out=dec.apply(f,raw,queries)[s];dt[name]=(time.perf_counter_ns()-t)/1e6;assert np.array_equal(out[:,[0,2,3,4,5,6]],raw[:,[0,2,3,4,5,6]]) and len(set(out[:,1]))==len(out);rows[name].extend(export(out))
    for act in dec.actions[before:]:
     q=next(q for q in queries if q['new_ID']==act['new_ID']);ii=queries.index(q) if False else next(i for i,z in enumerate(queries) if z is q);src=next(r for r in q['candidates'] if r['old_ID']==act['old_ID']);allactions.append(dict(phase=phase,scene=seq,method=name,**act,new_refs=q['new_refs'],source_high_refs=src['high_refs'],memory_refs=context[ii]['refs'].get(act['old_ID'],src['high_refs']),birth=q['birth']))
   rows['V82'].extend(export(raw));t=time.perf_counter_ns();stream.step(fr['events'],d,v);stepms=(time.perf_counter_ns()-t)/1e6;t=time.perf_counter_ns();bank.step(fr['events'],d,v,f);bankms=(time.perf_counter_ns()-t)/1e6
   for name in retainedmethods[1:]:sp=specs[name];extra=buildms+bankms if sp['mode']!='baseline' else 0;timings.append(dict(scene=seq,frame=f,method=name,in_summary=f>10,relink_ms=queryms+dt[name]+stepms+extra,queries=len(queries),memory_ready_pairs=sum(int(z['mask'].any(1).sum()) for z in context)))
   if f==1 or f%100==0 or f==N:
    for name in retainedmethods[1:]:sp=specs[name];state=dict(stream=stream,aliases=decs[name].aliases)
    # Sample only baseline and raw strength1 arms; storage scope is the relink layer.
    for name in retainedmethods[1:]:
     sp=specs[name]
     if sp['mode']!='baseline' and sp['strength']!=1:continue
     state=dict(stream=stream,aliases=decs[name].aliases)
     if sp['mode']!='baseline':state['bank']=dict(entries=bank.entries,good=bank.good)
     memories.append(dict(scene=seq,frame=f,method=name,relink_state_bytes=sizes(state),bank_vectors=sum(len(z) for z in bank.entries.values()) if sp['mode']!='baseline' else 0))
  for name,rr in rows.items():
   sp=specs.get(name);refname=f'V95_s{sp["seed"]}' if sp and sp['mode']!='baseline' and sp['strength']==0 else name
   if name.startswith('V95') or refname!=name:
    s=int(refname.split('_s')[-1]);path=c.reference.old.OUT/f'tracking/oof_train/MOT17/trackers/NN_s{s}_b{p["biases"][str(s)]}/data/{seq}.txt' if phase=='train' else c.reference.prev.parent.OUT/f'tracking/external/MOT17/trackers/V95_s{s}/data/{seq}.txt';old=np.loadtxt(path,delimiter=',',ndmin=2);new=np.asarray(rr);assert old.shape==new.shape and old.tobytes()==new.tobytes(),(phase,seq,name,'baseline/zero');checks.append(dict(scene=seq,method=name,baseline_or_zero_exact=True))
   if name not in retainedmethods:continue
   path=c.OUT/f'tracking/{phase}/MOT17/trackers'/name/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),boxes_preserved=True,GT_runtime=False));files.append(dict(path=str(path),sha256=c.sha(path)))
  for (mode,s),m in models.items():assert all(torch.equal(v,initial[mode,s][k]) for k,v in m.state_dict().items())
  layout[seq]=dict(validation_frames=N,first_original_frame=1);policyinfo.update(specs);print('V115 REPLAY',phase,seq,N,'baseline/zero exact',flush=True)
 c.write(c.OUT/f'{phase}_runtime.csv',timings);c.write(c.OUT/f'{phase}_memory.csv',memories);c.save(c.OUT/f'{phase}_actions.json',allactions);c.save(c.OUT/f'{phase}_methods.json',retainedmethods);c.save(c.OUT/f'{phase}_specs.json',policyinfo);c.save(c.OUT/f'{phase}_layout.json',layout);c.save(c.OUT/f'{phase}_complete.json',dict(files=files,checks=checks,no_GT_runtime=True,weights_buffers_unchanged=True));c.verify()
if __name__=='__main__':
 import argparse
 a=argparse.ArgumentParser();a.add_argument('--phase',choices=['train','external'],required=True);main(a.parse_args().phase)
