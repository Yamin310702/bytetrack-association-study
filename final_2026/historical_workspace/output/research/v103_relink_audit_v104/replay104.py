"""Causal output-ID diagnostic interventions. No GT read or model changes."""
import common104 as c
import json,torch,numpy as np,csv,configparser,inspect
from features96 import Stream
import decoder96 as dec
from model95 import load

def plain(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,(np.integer,np.floating,np.bool_)):return x.item()
 raise TypeError(type(x))
def save(path,x):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(x,default=plain,indent=2))

def main():
 p=c.verify();q=c.a.verify();assert not (c.OUT/'replay_started.json').exists();c.save(c.OUT/'replay_started.json',dict(no_GT_runtime=True,plan_sha256=c.sha(c.OUT/'plan.json')));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);original=dec.assign;ctx={};complete=[]
 def hook(reward,allowed):
  loc=inspect.currentframe().f_back.f_locals;queries=loc['queries'];sources=loc['sources'];aliases=dict(loc['al']);rw=reward.copy();mask=allowed.copy();overrides=[];mode=ctx['mode'];mapping=ctx['mapping'];bound=1+float(np.maximum(reward,0).sum())
  for i,query in enumerate(queries):
   key=(ctx['frame'],query['new_ID']);force=(mode=='reference_all') or (key in mapping)
   if not force:continue
   want=ctx['reference'].get(key) if mode=='reference_all' else mapping[key];eligible=want in sources and bool(allowed[i,sources.index(want)]) if want is not None else True;mask[i,:]=False
   if want is not None and eligible:mask[i,sources.index(want)]=True;rw[i,sources.index(want)]=bound
   overrides.append(dict(frame=key[0],new_ID=key[1],requested_old_ID=want,originally_eligible=eligible))
  pairs=original(rw,mask)
  for r in overrides:
   actual=next((sources[j] for i,j in pairs if queries[i]['new_ID']==r['new_ID']),None);r['actual_old_ID']=actual
   if r['originally_eligible']:assert actual==r['requested_old_ID']
  ctx['attempts'].extend(overrides)
  if ctx['name'] in ['V95','V103']:
   for i,query in enumerate(queries):
    candidates=[]
    for r in query['candidates']:
     j=sources.index(r['old_ID']);candidates.append(dict(old_ID=r['old_ID'],structurally_allowed=r['allowed'],alias_allowed=bool(allowed[i,j]),advantage=float(reward[i,j]),high_refs=r['high_refs'],recent_refs=r['recent_refs'],x=r['x']))
    ctx['queries'].append(dict(method=ctx['name'],frame=ctx['frame'],new_ID=query['new_ID'],birth=query['birth'],new_refs=query['new_refs'],candidates=candidates,query_features=query['query'],aliases_before=aliases,chosen_old_ID=next((sources[j] for ii,j in pairs if ii==i),None)))
  return pairs
 dec.assign=hook
 try:
  for t in p['targets']:
   seq=t['sequence'];seed=t['seed'];phase=t['phase'];cf=configparser.ConfigParser();cf.read(c.Path(c.a.V96.verify()['data_root'])/'train'/seq/'seqinfo.ini');N=int(cf['Sequence']['seqLength']);fps=float(cf['Sequence']['frameRate']);refspec=next(r for r in q['V95_model_and_bias'] if r['seed']==seed);old=load(refspec['path'])[0];new=load(c.a.OUT/'models'/f's{seed}/full.pt')[0];bias=json.loads((c.a.OUT/'selection.json').read_text())[str(seed)]['bias'];states=[{k:v.clone() for k,v in m.state_dict().items()} for m in [old,new]];refactions=json.loads((c.a.V96.OUT/'decisions'/f'{seq}.json').read_text())['actions'];reference={(r['frame'],r['new_ID']):r['old_ID'] for r in refactions if r['seed']==seed};modes={'V95':('none',{}),'V103':('none',{}),'restore_all':('restore',{(r['frame'],r['new_ID']):r['V95'] for r in t['differences']}),'reference_all':('reference_all',{})}
   for r in t['differences']:
    key=(r['frame'],r['new_ID']);modes[f'restore_f{key[0]}_n{key[1]}']=('restore',{key:r['V95']})
    if r['V103'] is not None:modes[f'drop_f{key[0]}_n{key[1]}']=('drop',{key:None})
   ds={name:dec.Decoder({seed:old if name=='V95' else new},{seed:refspec['bias'] if name=='V95' else bias}) for name in modes};rows={name:[] for name in ds};attempts={name:[] for name in ds};records=[];stream=Stream(fps)
   with np.load(c.a.cache('external',seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
   for fr,high in c.a.frames('external',seq):
    f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];queries=stream.queries(fr,high,d,v);raw=np.asarray(fr['outputs']).reshape(-1,7)
    for name,de in ds.items():
     mode,mapping=modes[name];ctx.update(name=name,mode=mode,mapping=mapping,frame=f,reference=reference,attempts=attempts[name],queries=records);rows[name].extend(dec.export(de.apply(f,raw,queries)[seed]))
    stream.step(fr['events'],d,v)
   assert f==N
   for name,variant in [('V95',f'V95_s{seed}'),('V103',f'selected_s{seed}')]:
    expected=np.loadtxt(c.a.OUT/f'tracking/external/MOT17/trackers/{variant}/data/{seq}.txt',delimiter=',',ndmin=2);actual=np.asarray(rows[name]);assert expected.shape==actual.shape and expected.tobytes()==actual.tobytes(),(phase,name,'reference mismatch')
   assert np.array_equal(np.asarray(rows['reference_all']),np.asarray(rows['V95'])),(phase,'forced-reference control mismatch')
   manifest=[];base=np.asarray(rows['V95'])
   for name,rr in rows.items():
    arr=np.asarray(rr);assert arr.shape==base.shape and np.array_equal(arr[:,[0,2,3,4,5,6,7,8,9]],base[:,[0,2,3,4,5,6,7,8,9]]);assert len(np.unique(arr[:,:2],axis=0))==len(arr);path=c.OUT/f'tracking/{phase}/MOT17/trackers/{name}/data/{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
    c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),GT_runtime=False,diagnostic_not_deployable=True));manifest.append(dict(path=str(path),sha256=c.sha(path)))
   assert all(all(torch.equal(v,st[k]) for k,v in m.state_dict().items()) for m,st in zip([old,new],states));save(c.OUT/f'{phase}_queries.json',records);save(c.OUT/f'{phase}_actions_collisions.json',{name:dict(actions=de.actions,collisions=de.collisions,overrides=attempts[name]) for name,de in ds.items()});c.save(c.OUT/f'{phase}_layout.json',{seq:dict(validation_frames=N,first_original_frame=1)});c.save(c.OUT/f'{phase}_complete.json',dict(methods=list(ds),predictions=manifest,source_prediction_controls_byte_exact=True,forced_reference_all_byte_exact=True,all_boxes_scores_orders_exact=True,all_weights_buffers_unchanged=True,no_GT_runtime=True));complete.append(dict(phase=phase,variants=len(ds),frames=N));print('DIAGNOSTIC REPLAY',phase,'variants',len(ds),'frames',N,flush=True)
 finally:dec.assign=original
 c.save(c.OUT/'replay_complete.json',complete);c.verify()
if __name__=='__main__':main()
