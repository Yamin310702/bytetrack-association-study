"""Frozen training-prefix OOF replay; one read gate ablation, no fitting."""
import common116 as c
import json,csv,numpy as np,torch,time
from features96 import Stream
from decoder96 import Decoder,export
from model95 import load as teacherload
from model115 import load
from bank114 import Bank
from runtime115 import Adapter,enrich
from read116 import ReadFlags

def main():
 p=c.verify();assert not(c.OUT/'train_started.json').exists();c.save(c.OUT/'train_started.json',dict(plan_sha256=c.sha(c.OUT/'plan.json'),GT_runtime=False));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);files=[];checks=[];layout={};actions=[];timings=[];specs={};parent=c.parent.verify()
 for seq in p['selection_scenes']:
  fps,N,off,dd,vv,frames=c.parent.reference.scene('train',seq);models={(mode,s):load(next(r['path'] for r in p['model_files'] if r['mode']==mode and r['seed']==s and r['held_scene']==seq))[0] for mode in p['modes'] for s in p['seeds']};initial={k:{n:v.clone() for n,v in m.state_dict().items()} for k,m in models.items()};teachers={s:teacherload(next(r['path'] for r in parent['models'] if r['seed']==s and r['scene']==seq))[0] for s in p['seeds']};st=Stream(fps);bank=Bank(fps,capacity=8,overlap_limit=.3);read=ReadFlags();decs={};adapters={}
  for s in p['seeds']:
   name=f'V95_s{s}';decs[name]=Decoder({s:teachers[s]},{s:p['biases'][str(s)]});specs[name]=dict(seed=s,mode='baseline',read='baseline')
  for mode in p['modes']:
   for s in p['seeds']:
    for arm in ['original','target_read']:
     name=f'{mode}_s{s}_{arm}';adapters[name]=Adapter(models[mode,s],1.);decs[name]=Decoder({s:adapters[name]},{s:p['biases'][str(s)]});specs[name]=dict(seed=s,mode=mode,read=arm)
  rows={'V82':[]}|{k:[] for k in decs}
  for fr,hi in frames:
   f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];raw=np.asarray(fr['outputs']).reshape(-1,7);qs=st.queries(fr,hi,d,v);old=enrich(qs,st,bank,d,v,f);new=read.enrich(qs,st,bank,d,v,f)
   for o,a in zip(old,new):
    assert np.all(~o['mask']|a['mask']);assert np.array_equal(o['memory'][o['mask']],a['memory'][o['mask']]);assert np.array_equal(o['current'],a['current'])
   order=list(decs);z=f%len(order);order=order[z:]+order[:z]
   for name in order:
    dec=decs[name];sp=specs[name];ctx=new if sp['read']=='target_read' else old
    if name in adapters:adapters[name].bind(ctx)
    before=len(dec.actions);start=time.perf_counter_ns();out=dec.apply(f,raw,qs)[sp['seed']];timings.append(dict(scene=seq,frame=f,method=name,decoder_ms=(time.perf_counter_ns()-start)/1e6,queries=len(qs)));assert np.array_equal(out[:,[0,2,3,4,5,6]],raw[:,[0,2,3,4,5,6]]) and len(set(out[:,1]))==len(out);rows[name].extend(export(out))
    for act in dec.actions[before:]:
     j=next(i for i,q in enumerate(qs) if q['new_ID']==act['new_ID']);q=qs[j];src=next(r for r in q['candidates'] if r['old_ID']==act['old_ID']);actions.append(dict(scene=seq,method=name,**act,new_refs=q['new_refs'],source_high_refs=src['high_refs'],memory_refs=ctx[j]['refs'].get(act['old_ID'],src['high_refs']),birth=q['birth']))
   rows['V82'].extend(export(raw));st.step(fr['events'],d,v);bank.step(fr['events'],d,v,f);read.step(fr['events'],d,f)
  for name,rr in rows.items():
   sp=specs.get(name);refname=(f'{sp["mode"]}_s{sp["seed"]}_a100' if sp and sp['read']=='original' else name)
   if not sp or sp['read']!='target_read':
    prior=c.parent.OUT/f'tracking/train/MOT17/trackers/{refname}/data/{seq}.txt';a=np.loadtxt(prior,delimiter=',',ndmin=2);b=np.asarray(rr);assert a.shape==b.shape and a.tobytes()==b.tobytes(),(seq,name,'archive mismatch');checks.append(dict(scene=seq,method=name,archive_array_exact=True))
   path=c.OUT/f'tracking/train/MOT17/trackers/{name}/data/{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),boxes_preserved=True,GT_runtime=False));files.append(dict(path=str(path),sha256=c.sha(path)))
  for k,m in models.items():assert all(torch.equal(v,initial[k][n]) for n,v in m.state_dict().items())
  layout[seq]=dict(validation_frames=N,first_original_frame=1);print('V116 REPLAY',seq,N,'10 archived control arrays exact',flush=True)
 c.write(c.OUT/'train_decoder_timing.csv',timings);c.save(c.OUT/'train_actions.json',actions);c.save(c.OUT/'train_methods.json',list(rows));c.save(c.OUT/'train_specs.json',specs);c.save(c.OUT/'train_layout.json',layout);c.save(c.OUT/'train_complete.json',dict(files=files,checks=checks,no_GT_runtime=True,weights_buffers_unchanged=True,source_writer_unchanged=True));c.verify()
if __name__=='__main__':main()
