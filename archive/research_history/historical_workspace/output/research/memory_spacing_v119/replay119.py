import common119 as c
import numpy as np,torch,json,csv
from features96 import Stream
from decoder96 import Decoder,export
from model95 import load as teacherload
from model115 import load
from bank114 import Bank
from bank119 import Bank as SpacedBank
from read116 import ReadFlags
from runtime115 import Adapter
def main():
 p=c.verify();assert not(c.OUT/'replay_started.json').exists();c.save(c.OUT/'replay_started.json',dict(plan_sha256=c.sha(c.OUT/'plan.json'),model_lock_sha256=c.sha(c.parent.OUT/'model_lock.json'),GT_model_inputs=False));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);files=[];checks=[];layout={};actions=[];specs={};contexts=[]
 for seq in p['selection_scenes']:
  fps,N,off,dd,vv,frames=c.parent.parent.reference.scene('train',seq);models={s:load(next(r['path'] for r in p['model_files'] if r['seed']==s and r['held_scene']==seq))[0] for s in p['seeds']};initial={s:{k:v.clone() for k,v in m.state_dict().items()} for s,m in models.items()};teachers={s:teacherload(next(r['path'] for r in p['models'] if r['seed']==s and r['scene']==seq))[0] for s in p['seeds']};st=Stream(fps);banks={'control':Bank(fps,8,1.),'spacing1':SpacedBank(fps,8,1.,minimum_spacing=1)};read=ReadFlags();decs={};adapters={}
  for s in p['seeds']:
   name=f'V95_s{s}';decs[name]=Decoder({s:teachers[s]},{s:p['fixed']['biases'][str(s)]});specs[name]=dict(seed=s,arm='V95')
   for arm,strength in [('control',1.),('spacing1',1.),('zero',0.)]:
    name=f'{arm}_s{s}';adapters[name]=Adapter(models[s],strength);decs[name]=Decoder({s:adapters[name]},{s:p['fixed']['biases'][str(s)]});specs[name]=dict(seed=s,arm=arm)
  rows={'V82':[]}|{k:[] for k in decs}
  for fr,hi in frames:
   f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];raw=np.asarray(fr['outputs']).reshape(-1,7);qs=st.queries(fr,hi,d,v);ctx={arm:read.enrich(qs,st,b,d,v,f) for arm,b in banks.items()}
   for q,old,new in zip(qs,ctx['control'],ctx['spacing1']):contexts.append(dict(scene=seq,frame=f,new_ID=q['new_ID'],original_ready_pairs=int(old['mask'].any(1).sum()),new_ready_pairs=int(new['mask'].any(1).sum()),changed_memory=not(np.array_equal(old['memory'],new['memory']) and np.array_equal(old['mask'],new['mask']) and np.array_equal(old['meta'],new['meta']))))
   for name,dec in decs.items():
    sp=specs[name];arm=sp['arm'];context=ctx['spacing1' if arm in ['spacing1','zero'] else 'control']
    if name in adapters:adapters[name].bind(context)
    before=len(dec.actions);out=dec.apply(f,raw,qs)[sp['seed']];assert np.array_equal(out[:,[0,2,3,4,5,6]],raw[:,[0,2,3,4,5,6]]) and len(set(out[:,1]))==len(out);rows[name].extend(export(out))
    for act in dec.actions[before:]:
     j=next(i for i,q in enumerate(qs) if q['new_ID']==act['new_ID']);q=qs[j];src=next(x for x in q['candidates'] if x['old_ID']==act['old_ID']);actions.append(dict(scene=seq,method=name,**act,new_refs=q['new_refs'],source_high_refs=src['high_refs'],memory_refs=context[j]['refs'].get(act['old_ID'],src['high_refs']),birth=q['birth']))
   rows['V82'].extend(export(raw));st.step(fr['events'],d,v)
   for b in banks.values():b.step(fr['events'],d,v,f)
   read.step(fr['events'],d,f)
  for name,rr in rows.items():
   sp=specs.get(name);arm=sp['arm'] if sp else 'V82';s=sp['seed'] if sp else None;refname=f'relaxed_s{s}' if arm=='control' else f'V95_s{s}' if arm in ['V95','zero'] else 'V82'
   if arm!='spacing1':
    prior=c.previous.OUT/f'tracking/train/MOT17/trackers/{refname}/data/{seq}.txt';a=np.loadtxt(prior,delimiter=',',ndmin=2);b=np.asarray(rr);assert a.shape==b.shape and a.tobytes()==b.tobytes(),(seq,name);checks.append(dict(scene=seq,method=name,archive_exact=True,zero_strength=arm=='zero'))
   if arm=='zero':continue
   path=c.OUT/f'tracking/train/MOT17/trackers/{name}/data/{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),boxes_preserved=True,GT_model_inputs=False));files.append(dict(path=str(path),sha256=c.sha(path)))
  for s,m in models.items():assert all(torch.equal(v,initial[s][k]) for k,v in m.state_dict().items())
  layout[seq]=dict(validation_frames=N,first_original_frame=1);print('V119 REPLAY',seq,N,'controls/zero exact',flush=True)
 c.save(c.OUT/'train_actions.json',actions);c.save(c.OUT/'train_contexts.json',contexts);c.save(c.OUT/'train_methods.json',[name for name in rows if not name.startswith('zero_')]);c.save(c.OUT/'train_specs.json',specs);c.save(c.OUT/'train_layout.json',layout);c.save(c.OUT/'train_complete.json',dict(files=files,checks=checks,GT_model_inputs=False,weights_buffers_unchanged=True,single_spacing_parameter_changed=True,real_fps_preserved=True,minimum_two_real_samples=True));c.verify()
if __name__=='__main__':main()
