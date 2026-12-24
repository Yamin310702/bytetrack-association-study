"""Exact enabled V106 controls and causal pending-commit rejection diagnostics."""
import common107 as c
import numpy as np,torch,json,csv,configparser,inspect
from features96 import Stream
import decoder96 as d95
from model95 import load as load95
import pending105 as pend
from model105 import load

def plain(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,(np.integer,np.floating,np.bool_)):return x.item()
 raise TypeError(type(x))
def save(path,x):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(x,default=plain,indent=2))

def main():
 p=c.verify();parent=c.a.verify();assert not (c.OUT/'replay_started.json').exists();c.save(c.OUT/'replay_started.json',dict(GT_runtime=False,plan_sha256=c.sha(c.OUT/'plan.json')));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);op=pend.assign;oi=d95.assign;ctx={};completed=[]
 def pending_hook(reward,allowed):
  loc=inspect.currentframe().f_back.f_locals;qs=loc['queries'];src=loc['sources'];basepairs=op(reward,allowed);mask=allowed.copy();dropped=[]
  if ctx['mode']=='all':mask[:]=False
  else:
   for i,j in basepairs:
    key=(ctx['frame'],qs[i]['new_ID'],src[j])
    if key in ctx['drop']:
     mask[i,:]=False;ctx['retire'].append(qs[i]['new_ID']);dropped.append(dict(frame=key[0],new_ID=key[1],old_ID=key[2],retired=True))
  pairs=op(reward,mask) if ctx['mode']=='all' or dropped else basepairs;ctx['drops'].extend(dropped)
  if ctx['name']=='V106':
   for i,q in enumerate(qs):ctx['querylog'].append(dict(stage='pending',frame=ctx['frame'],new_ID=q['new_ID'],age=q['age'],aliases_before=dict(loc['self'].aliases),chosen=next((src[j] for ii,j in pairs if ii==i),None),new_refs=q['new_refs'],candidates=[dict(old_ID=r['old_ID'],alias_allowed=bool(allowed[i,src.index(r['old_ID'])]),advantage=float(reward[i,src.index(r['old_ID'])]),high_refs=r['high_refs'],recent_refs=r['recent_refs']) for r in q['candidates']]))
  return pairs
 def immediate_hook(reward,allowed):
  loc=inspect.currentframe().f_back.f_locals;qs=loc['queries'];src=loc['sources'];pairs=oi(reward,allowed)
  if ctx['name'] in ['V95','V106']:
   for i,q in enumerate(qs):ctx['querylog'].append(dict(stage='immediate',method=ctx['name'],frame=ctx['frame'],new_ID=q['new_ID'],birth=q['birth'],aliases_before=dict(loc['al']),chosen=next((src[j] for ii,j in pairs if ii==i),None),new_refs=q['new_refs'],candidates=[dict(old_ID=r['old_ID'],alias_allowed=bool(allowed[i,src.index(r['old_ID'])]),structural_allowed=r['allowed'],advantage=float(reward[i,src.index(r['old_ID'])]),high_refs=r['high_refs'],recent_refs=r['recent_refs']) for r in q['candidates']]))
  return pairs
 pend.assign=pending_hook;d95.assign=immediate_hook
 try:
  for t in p['targets']:
   seq=t['sequence'];seed=t['seed'];phase=t['phase'];root=c.Path(c.a.a.a.V96.verify()['data_root'])/'train'/seq;cf=configparser.ConfigParser();cf.read(root/'seqinfo.ini');N=int(cf['Sequence']['seqLength']);fps=float(cf['Sequence']['frameRate']);refspec=next(r for r in parent['V95_model_and_bias'] if r['seed']==seed);ref=load95(refspec['path'])[0];m=load(c.a.a.OUT/'models'/f's{seed}/full.pt')[0];states=[{k:v.clone() for k,v in mm.state_dict().items()} for mm in [ref,m]];modes={'V106':('none',set()),'disable_pending':('all',set())}
   for r in t['pending_actions']:modes[f'drop_f{r["frame"]}_n{r["new_ID"]}']=('single',{(r['frame'],r['new_ID'],r['old_ID'])})
   for label in sorted({r['semantic_label'] for r in t['pending_actions']}):modes['group_'+label]=('group',{(r['frame'],r['new_ID'],r['old_ID']) for r in t['pending_actions'] if r['semantic_label']==label})
   stream=Stream(fps);reference=d95.Decoder({seed:ref},{seed:refspec['bias']});ims={name:d95.Decoder({seed:ref},{seed:refspec['bias']}) for name in modes};ds={name:pend.Decoder(m,0,1) for name in modes};ps={name:pend.Pending(fps) for name in modes}
   for name in modes:ds[name].aliases=ims[name].aliases[seed]
   rows={name:[] for name in ['V95']+list(modes)};drops={name:[] for name in modes};queries=[];maps=[]
   with np.load(c.a.a.a.cache('external',seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
   for fr,high in c.a.a.a.frames('external',seq):
    f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];raw=np.asarray(fr['outputs']).reshape(-1,7);qs=stream.queries(fr,high,d,v);reg=pend.register(qs,stream);ctx.update(name='V95',frame=f,querylog=queries);base=reference.apply(f,raw,qs)[seed];rows['V95'].extend(d95.export(base));outmaps={}
    for name,(mode,drop) in modes.items():
     ctx.update(name=name,frame=f,mode=mode,drop=drop,retire=[],drops=drops[name],querylog=queries);pending=ps[name];pending.add(reg);ims[name].apply(f,raw,qs);al=ds[name].aliases
     for new in list(pending.pending):
      if new in al or new in al.values():pending.pending.pop(new)
     pqs=pending.build(fr,high,d,v,stream);out,commits=ds[name].apply(f,raw,pqs);rows[name].extend(d95.export(out));pending.finish(f,commits+ctx['retire'])
     if name=='V106':outmaps={int(r[1]):int(o[1]) for r,o in zip(raw,out)}
    maps.append(dict(frame=f,raw_ids=[int(r[1]) for r in raw],V106_ids=[outmaps[int(r[1])] for r in raw],V95_ids=[int(r[1]) for r in base]));stream.step(fr['events'],d,v)
   assert f==N
   for name,variant in [('V95',f'V95_s{seed}'),('V106',f'raw_s{seed}')]:
    expected=np.loadtxt(c.a.OUT/f'tracking/external/MOT17/trackers/{variant}/data/{seq}.txt',delimiter=',',ndmin=2);actual=np.asarray(rows[name]);assert expected.shape==actual.shape and expected.tobytes()==actual.tobytes(),(phase,name,'control mismatch')
   assert np.array_equal(np.asarray(rows['disable_pending']),np.asarray(rows['V95']));manifest=[];base=np.asarray(rows['V95']);enabled=np.asarray(rows['V106'])
   for name,rr in rows.items():
    arr=np.asarray(rr);assert arr.shape==base.shape and np.array_equal(arr[:,[0,2,3,4,5,6,7,8,9]],base[:,[0,2,3,4,5,6,7,8,9]]);assert len(np.unique(arr[:,:2],axis=0))==len(arr)
    if name.startswith('drop_'):
     assert len(drops[name])==1,(phase,name,'single not applied exactlyonce');f0=drops[name][0]['frame'];assert np.array_equal(arr[arr[:,0]<f0],enabled[enabled[:,0]<f0]),(phase,name,'pastchanged')
    path=c.OUT/f'tracking/{phase}/MOT17/trackers/{name}/data/{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
    c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),diagnostic_only=True,GT_runtime=False,past_prefix_unchanged=True));manifest.append(dict(path=str(path),sha256=c.sha(path)))
   assert all(all(torch.equal(v,st[k]) for k,v in mm.state_dict().items()) for mm,st in zip([ref,m],states));save(c.OUT/f'{phase}_queries.json',queries);save(c.OUT/f'{phase}_raw_mapping.json',maps);save(c.OUT/f'{phase}_decisions.json',{name:dict(immediate=ims[name].actions,pending=ds[name].actions,immediate_collisions=ims[name].collisions,pending_collisions=ds[name].collisions,dropped=drops[name]) for name in modes});c.save(c.OUT/f'{phase}_layout.json',{seq:dict(validation_frames=N,first_original_frame=1)});c.save(c.OUT/f'{phase}_complete.json',dict(methods=list(rows),predictions=manifest,V95_and_rawV106_exact=True,disable_pending_equals_V95_exact=True,all_single_prefixes_unchanged=True,all_weights_buffers_unchanged=True,GT_runtime=False));completed.append(dict(phase=phase,variants=len(rows),frames=N));print('SWITCH AUDIT REPLAY',phase,'variants',len(rows),flush=True)
 finally:pend.assign=op;d95.assign=oi
 c.save(c.OUT/'replay_complete.json',completed);c.verify()
if __name__=='__main__':main()
