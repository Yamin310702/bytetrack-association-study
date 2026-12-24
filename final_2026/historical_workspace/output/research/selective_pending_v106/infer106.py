"""Selective waiting; trained V105 heads unchanged, original V95 strong links immediate."""
import common106 as c
import json,torch,numpy as np,csv,configparser
from features96 import Stream
from decoder96 import Decoder as V95Decoder,export
from model95 import load as load95
from pending105 import Pending,Decoder,register
from model105 import load

def main(phase):
 p=c.verify();assert not (c.OUT/f'{phase}_started.json').exists();sel=None
 if phase=='external':
  sel=json.loads((c.OUT/'selection.json').read_text());assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256']
 c.save(c.OUT/f'{phase}_started.json',dict(plan_sha256=c.sha(c.OUT/'plan.json'),no_GT_runtime=True,selection_sha256=c.sha(c.OUT/'selection.json') if sel else None));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);refs={r['seed']:load95(r['path'])[0] for r in p['V95_model_and_bias']};bias={r['seed']:r['bias'] for r in p['V95_model_and_bias']};refstates={s:{k:v.clone() for k,v in m.state_dict().items()} for s,m in refs.items()};inputs=[dict(seq=i['sequence'],N=p['train_end'][i['sequence']],fps=i['info']['fps']) for i in c.a.a.a.inputs()] if phase=='oof' else []
 if phase=='external':
  for seq in p['selected']:
   cf=configparser.ConfigParser();cf.read(c.Path(c.a.a.V96.verify()['data_root'])/'train'/seq/'seqinfo.ini');inputs.append(dict(seq=seq,N=int(cf['Sequence']['seqLength']),fps=float(cf['Sequence']['frameRate'])))
 manifest=[];checks=[];layout={};actions=[];immediate_actions=[];waits=[];collisions=[]
 for inp in inputs:
  seq=inp['seq'];mods={s:load(c.a.OUT/'models'/f's{s}'/('full.pt' if phase=='external' else f'oof/{seq}.pt'))[0] for s in p['seeds']};initial={s:{k:v.clone() for k,v in m.state_dict().items()} for s,m in mods.items()};arms={}
  for s in p['seeds']:
   arms[f'immediate_only_s{s}']=(s,0,0,False)
   if phase=='oof':
    for tau in [0,.5,1]:
     for b in [0,1,2,4]:arms[f'new_s{s}_t{tau}_b{b}']=(s,tau,b,True)
   else:
    arms[f'raw_s{s}']=(s,0,0,True)
    if sel[str(s)]['enabled']:arms[f'selected_s{s}']=(s,sel[str(s)]['tau'],sel[str(s)]['bias'],True)
  old=V95Decoder(refs,bias);stream=Stream(inp['fps']);ps={name:Pending(inp['fps']) for name in arms};im={name:V95Decoder({s:refs[s]},{s:bias[s]+tau}) for name,(s,tau,b,en) in arms.items()};ds={name:Decoder(mods[s],b,1) for name,(s,tau,b,en) in arms.items()}
  for name,(s,tau,b,en) in arms.items():ds[name].aliases=im[name].aliases[s]
  methods=['V82']+[f'V95_s{s}' for s in p['seeds']]+list(arms)
  if phase=='external':methods +=[f'selected_s{s}' for s in p['seeds'] if not sel[str(s)]['enabled']]
  rows={name:[] for name in methods}
  with np.load(c.a.a.cache(phase,seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
  for fr,high in c.a.a.frames(phase,seq):
   f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];raw=np.asarray(fr['outputs']).reshape(-1,7);queries=stream.queries(fr,high,d,v);registered=register(queries,stream);rows['V82'].extend(export(raw))
   for s,rr in old.apply(f,raw,queries).items():rows[f'V95_s{s}'].extend(export(rr))
   for name,(s,tau,b,en) in arms.items():
    pending=ps[name];pending.add(registered);rr=im[name].apply(f,raw,queries)[s]
    if en:
     al=ds[name].aliases
     for new in list(pending.pending):
      if new in al or new in al.values():pending.pending.pop(new)
     qs=pending.build(fr,high,d,v,stream);rr,commits=ds[name].apply(f,raw,qs);pending.finish(f,commits)
    else:pending.finish(f,[])
    rows[name].extend(export(rr))
   stream.step(fr['events'],d,v)
   if f%300==0:print('SELECTIVE',phase,seq,f,'/',inp['N'],flush=True)
  assert f==inp['N']
  for s in p['seeds']:
   ref=c.a.a.a.OUT/'tracking/mining/MOT17/trackers'/f'V95_s{s}/data/{seq}.txt' if phase=='oof' else c.a.a.V96.OUT/'tracking/external/MOT17/trackers'/f'V95_s{s}/data/{seq}.txt';expected=np.loadtxt(ref,delimiter=',',ndmin=2);actual=np.asarray(rows[f'V95_s{s}']);assert expected.shape==actual.shape and expected.tobytes()==actual.tobytes();assert np.array_equal(np.asarray(rows[f'immediate_only_s{s}']),actual);assert all(torch.equal(v,initial[s][k]) for k,v in mods[s].state_dict().items())
   if phase=='external' and not sel[str(s)]['enabled']:rows[f'selected_s{s}']=rows[f'V95_s{s}']
  base=np.asarray(rows['V82'])
  for method,rr in rows.items():
   arr=np.asarray(rr);assert arr.shape==base.shape and np.array_equal(arr[:,[0,2,3,4,5,6,7,8,9]],base[:,[0,2,3,4,5,6,7,8,9]]);assert len(np.unique(arr[:,:2],axis=0))==len(arr);path=c.OUT/f'tracking/{phase}/MOT17/trackers/{method}/data/{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),GT_runtime=False,past_outputs_never_rewritten=True));manifest.append(dict(path=str(path),sha256=c.sha(path)))
  for name,de in ds.items():
   actions.extend(dict(scene=seq,method=name,**r) for r in de.actions);waits.extend(dict(scene=seq,method=name,**r) for r in de.waits);collisions.extend(dict(scene=seq,method=name,stage='pending',**r) for r in de.collisions);immediate_actions.extend(dict(scene=seq,method=name,**r) for r in im[name].actions);collisions.extend(dict(scene=seq,method=name,stage='immediate',**r) for r in im[name].collisions)
  layout[seq]=dict(validation_frames=inp['N'],first_original_frame=1);checks.append(dict(sequence=seq,frames=inp['N'],all_V95_byte_exact=True,all_immediate_only_controls_exact=True,all_geometry_and_unique_ID_exact=True,all_models_frozen=True));print('SELECTIVE COMPLETE',phase,seq,flush=True)
 assert all(all(torch.equal(v,refstates[s][k]) for k,v in m.state_dict().items()) for s,m in refs.items())
 for name,data in [('actions',actions),('immediate_actions',immediate_actions),('waits',waits),('collisions',collisions)]:c.save(c.OUT/f'{phase}_{name}.json',data)
 c.save(c.OUT/f'{phase}_layout.json',layout);c.save(c.OUT/f'{phase}_complete.json',dict(methods=methods,predictions=manifest,checks=checks,no_GT_runtime=True));c.verify()
if __name__=='__main__':
 import argparse;q=argparse.ArgumentParser();q.add_argument('--phase',choices=['oof','external'],required=True);main(q.parse_args().phase)
