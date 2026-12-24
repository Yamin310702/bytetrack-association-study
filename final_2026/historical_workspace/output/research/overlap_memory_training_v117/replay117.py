import common117 as c
import json,csv,numpy as np,torch,pickle
from features96 import Stream
from decoder96 import Decoder,export
from model95 import load as teacherload
from model115 import load
from bank114 import Bank
from runtime115 import Adapter,enrich
from read116 import ReadFlags
def main():
 p=c.verify();assert not(c.OUT/'replay_started.json').exists();lock=json.loads((c.OUT/'model_lock.json').read_text());assert len(lock['files'])==12 and all(c.sha(r['path'])==r['sha256'] for r in lock['files']);oldlock=json.loads((c.parent.OUT/'model_lock.json').read_text());c.save(c.OUT/'replay_started.json',dict(model_lock_sha256=c.sha(c.OUT/'model_lock.json'),before_GT_evaluation=True));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);files=[];checks=[];layout={};actions=[];specs={};inputchecks=0;natural={(r['scene'],r['frame'],r['new_ID']):r for r in pickle.load((c.OUT/'natural.pkl').open('rb'))};vectors,_,_=c.parent.library()
 for seq in p['selection_scenes']:
  fps,N,off,dd,vv,frames=c.parent.reference.scene('train',seq);models={s:load(next(r['path'] for r in lock['files'] if r['seed']==s and r['held_scene']==seq))[0] for s in p['seeds']};oldmodels={s:load(next(r['path'] for r in oldlock['files'] if r['mode']=='corrupt' and r['seed']==s and r['held_scene']==seq))[0] for s in p['seeds']};initial={('new',s):{n:v.clone() for n,v in m.state_dict().items()} for s,m in models.items()}|{('old',s):{n:v.clone() for n,v in m.state_dict().items()} for s,m in oldmodels.items()};teachers={s:teacherload(next(r['path'] for r in p['models'] if r['seed']==s and r['scene']==seq))[0] for s in p['seeds']};st=Stream(fps);bank=Bank(fps,8,.3);read=ReadFlags();decs={};adapters={}
  for s in p['seeds']:
   name=f'V95_s{s}';decs[name]=Decoder({s:teachers[s]},{s:p['biases'][str(s)]});specs[name]=dict(seed=s,arm='V95')
   for arm,m,strength in [('original_memory',oldmodels[s],1.),('unretrained_overlap_read',oldmodels[s],1.),('trained_overlap_read',models[s],1.),('zero',models[s],0.)]:
    name=f'{arm}_s{s}';adapters[name]=Adapter(m,strength);decs[name]=Decoder({s:adapters[name]},{s:p['biases'][str(s)]});specs[name]=dict(seed=s,arm=arm)
  rows={'V82':[]}|{k:[] for k in decs}
  for fr,hi in frames:
   f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];raw=np.asarray(fr['outputs']).reshape(-1,7);qs=st.queries(fr,hi,d,v);strict=enrich(qs,st,bank,d,v,f);relaxed=read.enrich(qs,st,bank,d,v,f)
   for q,z in zip(qs,relaxed):
    r=natural[seq,f,q['new_ID']];mask=r['memory']>=0;assert np.array_equal(z['mask'],mask);assert np.array_equal(z['memory'][mask],vectors[r['memory'][mask]]);assert np.array_equal(z['meta'],r['meta']);assert np.array_equal(z['current'],vectors[r['current']]);assert np.array_equal(q['pair'],r['pair']) and np.array_equal(q['query'],r['query']);inputchecks+=1
   for name,dec in decs.items():
    sp=specs[name];ctx=strict if sp['arm']=='original_memory' else relaxed
    if name in adapters:adapters[name].bind(ctx)
    before=len(dec.actions);out=dec.apply(f,raw,qs)[sp['seed']];assert np.array_equal(out[:,[0,2,3,4,5,6]],raw[:,[0,2,3,4,5,6]]) and len(set(out[:,1]))==len(out);rows[name].extend(export(out))
    for act in dec.actions[before:]:
     j=next(i for i,q in enumerate(qs) if q['new_ID']==act['new_ID']);q=qs[j];src=next(x for x in q['candidates'] if x['old_ID']==act['old_ID']);actions.append(dict(scene=seq,method=name,**act,new_refs=q['new_refs'],source_high_refs=src['high_refs'],memory_refs=ctx[j]['refs'].get(act['old_ID'],src['high_refs']),birth=q['birth']))
   rows['V82'].extend(export(raw));st.step(fr['events'],d,v);bank.step(fr['events'],d,v,f);read.step(fr['events'],d,f)
  for name,rr in rows.items():
   sp=specs.get(name);arm=sp['arm'] if sp else 'V82';s=sp['seed'] if sp else None;refname='V82' if arm=='V82' else f'V95_s{s}' if arm in ['V95','zero'] else f'corrupt_s{s}_original' if arm=='original_memory' else f'corrupt_s{s}_target_read'
   if arm!='trained_overlap_read':
    prior=c.previous.OUT/f'tracking/train/MOT17/trackers/{refname}/data/{seq}.txt';a=np.loadtxt(prior,delimiter=',',ndmin=2);b=np.asarray(rr);assert a.shape==b.shape and a.tobytes()==b.tobytes(),(seq,name);checks.append(dict(scene=seq,method=name,archive_exact=True,zero_strength=arm=='zero'))
   if arm=='zero':continue
   path=c.OUT/f'tracking/train/MOT17/trackers/{name}/data/{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),boxes_preserved=True,GT_runtime=False));files.append(dict(path=str(path),sha256=c.sha(path)))
  for kind,mm in [('new',models),('old',oldmodels)]:
   for s,m in mm.items():assert all(torch.equal(v,initial[kind,s][n]) for n,v in m.state_dict().items())
  layout[seq]=dict(validation_frames=N,first_original_frame=1);print('V117 REPLAY',seq,N,'controls/zero exact',flush=True)
 c.save(c.OUT/'train_actions.json',actions);c.save(c.OUT/'train_methods.json',[name for name in rows if not name.startswith('zero_')]);c.save(c.OUT/'train_specs.json',specs);c.save(c.OUT/'train_layout.json',layout);c.save(c.OUT/'train_complete.json',dict(files=files,checks=checks,no_GT_runtime=True,weights_buffers_unchanged=True,source_writer_unchanged=True,input_construction_queries_exact=inputchecks));c.verify()
if __name__=='__main__':main()
