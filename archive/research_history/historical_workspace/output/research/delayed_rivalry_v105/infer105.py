"""One causal raw history; each delayed arm has its own pending/alias state."""
import common105 as c
import json,torch,numpy as np,csv,configparser
from features96 import Stream
from decoder96 import Decoder as V95Decoder,export
from model95 import load as load95
from pending105 import Pending,Decoder,register
from model105 import load

def main(phase):
 p=c.verify();assert not (c.OUT/f'{phase}_started.json').exists();lock=json.loads((c.OUT/'models_lock.json').read_text())
 for z in lock['models']:
  for r in [z['full']]+z['folds']:assert c.sha(r['path'])==r['sha256']
 sel=None
 if phase=='external':
  sel=json.loads((c.OUT/'selection.json').read_text());assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256']
 c.save(c.OUT/f'{phase}_started.json',dict(no_GT_runtime=True,models_sha256=c.sha(c.OUT/'models_lock.json'),selection_sha256=c.sha(c.OUT/'selection.json') if sel else None));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);refs={r['seed']:load95(r['path'])[0] for r in p['V95_model_and_bias']};bias={r['seed']:r['bias'] for r in p['V95_model_and_bias']};refstates={s:{k:v.clone() for k,v in m.state_dict().items()} for s,m in refs.items()};inputs=[dict(seq=i['sequence'],N=p['train_end'][i['sequence']],fps=i['info']['fps']) for i in c.a.a.inputs()] if phase=='oof' else []
 if phase=='external':
  for seq in p['selected']:
   cf=configparser.ConfigParser();cf.read(c.Path(c.a.V96.verify()['data_root'])/'train'/seq/'seqinfo.ini');inputs.append(dict(seq=seq,N=int(cf['Sequence']['seqLength']),fps=float(cf['Sequence']['frameRate'])))
 manifest=[];checks=[];layout={};actions=[];decisions=[];waits=[];collisions=[];expiries=[]
 for inp in inputs:
  seq=inp['seq'];N=inp['N'];mods={s:load(c.OUT/'models'/f's{s}'/('full.pt' if phase=='external' else f'oof/{seq}.pt'))[0] for s in p['seeds']};states={s:{k:v.clone() for k,v in m.state_dict().items()} for s,m in mods.items()};arms={}
  if phase=='oof':
   for s in p['seeds']:
    for d in [1,2]:
     for b in [0,1,2,4]:arms[f'new_s{s}_d{d}_b{b}']=(s,d,b)
    arms[f'undelayed_s{s}']=(s,0,0)
  else:
   for s in p['seeds']:
    arms[f'raw_s{s}']=(s,1,0);arms[f'undelayed_s{s}']=(s,0,0)
    if sel[str(s)]['enabled']:arms[f'selected_s{s}']=(s,sel[str(s)]['delay'],sel[str(s)]['bias'])
  ds={name:Decoder(mods[s],b,d) for name,(s,d,b) in arms.items()};ps={name:Pending(inp['fps']) for name in arms};old=V95Decoder(refs,bias);stream=Stream(inp['fps']);methods=['V82']+[f'V95_s{s}' for s in p['seeds']]+list(arms)
  if phase=='external':methods +=[f'selected_s{s}' for s in p['seeds'] if not sel[str(s)]['enabled']]
  rows={m:[] for m in methods}
  with np.load(c.a.cache(phase,seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
  for fr,high in c.a.frames(phase,seq):
   f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];raw=np.asarray(fr['outputs']).reshape(-1,7);queries=stream.queries(fr,high,d,v);registered=register(queries,stream);rows['V82'].extend(export(raw))
   for s,rr in old.apply(f,raw,queries).items():rows[f'V95_s{s}'].extend(export(rr))
   for name,de in ds.items():
    pending=ps[name];pending.add(registered);qs=pending.build(fr,high,d,v,stream);rr,commits=de.apply(f,raw,qs);rows[name].extend(export(rr));pending.finish(f,commits)
   stream.step(fr['events'],d,v)
   if f%300==0:print('PENDING REPLAY',phase,seq,f,'/',N,flush=True)
  assert f==N
  for s in p['seeds']:
   ref=c.a.a.OUT/'tracking/mining/MOT17/trackers'/f'V95_s{s}/data/{seq}.txt' if phase=='oof' else c.a.V96.OUT/'tracking/external/MOT17/trackers'/f'V95_s{s}/data/{seq}.txt';expected=np.loadtxt(ref,delimiter=',',ndmin=2);actual=np.asarray(rows[f'V95_s{s}']);assert expected.shape==actual.shape and expected.tobytes()==actual.tobytes(),(phase,seq,s,'baseline mismatch');assert all(torch.equal(v,states[s][k]) for k,v in mods[s].state_dict().items())
   if phase=='external' and not sel[str(s)]['enabled']:rows[f'selected_s{s}']=rows[f'V95_s{s}']
  base=np.asarray(rows['V82'])
  for method,rr in rows.items():
   arr=np.asarray(rr);assert arr.shape==base.shape and np.array_equal(arr[:,[0,2,3,4,5,6,7,8,9]],base[:,[0,2,3,4,5,6,7,8,9]]);assert len(np.unique(arr[:,:2],axis=0))==len(arr);path=c.OUT/f'tracking/{phase}/MOT17/trackers/{method}/data/{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),GT_runtime=False,boxes_preserved=True,past_outputs_never_rewritten=True));manifest.append(dict(path=str(path),sha256=c.sha(path)))
  for name,de in ds.items():
   for dest,data in [(actions,de.actions),(decisions,de.decisions),(waits,de.waits),(collisions,de.collisions),(expiries,ps[name].expiries)]:dest.extend(dict(scene=seq,method=name,**r) for r in data)
  layout[seq]=dict(validation_frames=N,first_original_frame=1);checks.append(dict(sequence=seq,frames=N,all3_V95_byte_exact=True,all_geometry_exact=True,own_causal_pending_states=True,all_models_frozen=True));print('SCENE COMPLETE',phase,seq,'actions',[(name,len(de.actions)) for name,de in ds.items()],flush=True)
 assert all(all(torch.equal(v,refstates[s][k]) for k,v in m.state_dict().items()) for s,m in refs.items())
 for name,data in [('actions',actions),('decisions',decisions),('waits',waits),('collisions',collisions),('expiries',expiries)]:c.save(c.OUT/f'{phase}_{name}.json',data)
 c.save(c.OUT/f'{phase}_layout.json',layout);c.save(c.OUT/f'{phase}_complete.json',dict(methods=methods,predictions=manifest,checks=checks,no_GT_runtime=True));c.verify()
if __name__=='__main__':
 import argparse;q=argparse.ArgumentParser();q.add_argument('--phase',choices=['oof','external'],required=True);main(q.parse_args().phase)
