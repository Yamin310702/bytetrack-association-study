"""Causal replay of FIXED V82 observations; only protected V95 score correction can change identities."""
import common108 as c
import json,csv,torch,numpy as np,configparser,collections
from features96 import Stream
from decoder96 import Decoder,export
from model95 import load as load_reference
from model108 import load

def main(phase):
 p=c.verify();assert not (c.OUT/f'{phase}_started.json').exists();lock=json.loads((c.OUT/'model_lock.json').read_text());assert all(c.sha(r['path'])==r['sha256'] for r in lock['full']+lock['OOF']);selection=None
 if phase=='external':
  selection=json.loads((c.OUT/'selection.json').read_text());assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256']
 c.save(c.OUT/f'{phase}_started.json',dict(no_GT_runtime=True,model_lock_sha256=c.sha(c.OUT/'model_lock.json'),selection_sha256=c.sha(c.OUT/'selection.json') if selection else None));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);reference={r['seed']:load_reference(r['path'])[0] for r in p['V95_model_and_bias']};rbias={r['seed']:r['bias'] for r in p['V95_model_and_bias']};initial={s:{k:v.clone() for k,v in m.state_dict().items()} for s,m in reference.items()};layout={};checks=[];manifest=[];actions=[];decisions=[]
 inputs=[dict(seq=i['sequence'],N=p['train_end'][i['sequence']],fps=i['info']['fps']) for i in c.a.inputs()] if phase=='oof' else []
 if phase=='external':
  for seq in p['selected']:
   cf=configparser.ConfigParser();cf.read(c.Path(c.V96.verify()['data_root'])/'train'/seq/'seqinfo.ini');inputs.append(dict(seq=seq,N=int(cf['Sequence']['seqLength']),fps=float(cf['Sequence']['frameRate'])))
 methods=['V82']+[f'V95_s{s}' for s in p['seeds']]
 if phase=='oof':methods +=[f'new_s{s}_b{b}' for s in p['seeds'] for b in p['training']['bias_grid']]
 else:methods +=[f'raw_s{s}' for s in p['seeds']]+[f'selected_s{s}' for s in p['seeds']]
 for inp in inputs:
  seq=inp['seq'];N=inp['N'];mods={s:load(c.OUT/'models'/f's{s}'/('full.pt' if phase=='external' else f'oof/{seq}.pt'))[0] for s in p['seeds']};newinit={s:{k:v.clone() for k,v in m.state_dict().items()} for s,m in mods.items()};stream=Stream(inp['fps']);old=Decoder(reference,rbias);ds={}
  if phase=='oof':
   for s in p['seeds']:
    for b in p['training']['bias_grid']:ds[f'new_s{s}_b{b}']=(s,Decoder({s:mods[s]},{s:b}))
  else:
   for s in p['seeds']:
    ds[f'raw_s{s}']=(s,Decoder({s:mods[s]},{s:0}))
    if selection[str(s)]['enabled']:ds[f'selected_s{s}']=(s,Decoder({s:mods[s]},{s:selection[str(s)]['bias']}))
  with np.load(c.cache(phase,seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
  rows={m:[] for m in methods}
  for fr,high in c.frames(phase,seq):
   f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];raw=np.asarray(fr['outputs']).reshape(-1,7);queries=stream.queries(fr,high,d,v);rows['V82'].extend(export(raw))
   for s,rr in old.apply(f,raw,queries).items():rows[f'V95_s{s}'].extend(export(rr))
   for name,(s,decoder) in ds.items():rows[name].extend(export(decoder.apply(f,raw,queries)[s]))
   stream.step(fr['events'],d,v)
  assert f==N
  for s in p['seeds']:
   ref=c.a.OUT/'tracking/mining/MOT17/trackers'/f'V95_s{s}/data/{seq}.txt' if phase=='oof' else c.V96.OUT/'tracking/external/MOT17/trackers'/f'V95_s{s}/data/{seq}.txt';expected=np.loadtxt(ref,delimiter=',',ndmin=2);actual=np.asarray(rows[f'V95_s{s}']);assert expected.shape==actual.shape and expected.tobytes()==actual.tobytes(),(phase,seq,s,'V95 mismatch')
   if selection is not None and not selection[str(s)]['enabled']:rows[f'selected_s{s}']=rows[f'V95_s{s}']
   assert all(torch.equal(v,newinit[s][k]) for k,v in mods[s].state_dict().items())
  base=np.asarray(rows['V82'])
  for name,rr in rows.items():
   arr=np.asarray(rr);assert arr.shape==base.shape and np.array_equal(arr[:,[0,2,3,4,5,6,7,8,9]],base[:,[0,2,3,4,5,6,7,8,9]]);assert len(np.unique(arr[:,:2],axis=0))==len(arr);path=c.OUT/'tracking'/phase/'MOT17/trackers'/name/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   manifest.append(dict(path=str(path),sha256=c.sha(path)))
  for name,(s,de) in ds.items():
   actions.extend(dict(method=name,scene=seq,**r) for r in de.actions);decisions.extend(dict(method=name,scene=seq,**r) for r in de.decisions)
  layout[seq]=dict(validation_frames=N,first_original_frame=1);checks.append(dict(sequence=seq,frames=N,all3_V95_references_byte_exact=True,all_boxes_scores_orders_exact=True,unique_ID_eachframe=True,GT_runtime=False));print('RELINK',phase,seq,'new actions',[(name,len(de.actions)) for name,(s,de) in ds.items()],flush=True)
 assert all(all(torch.equal(v,initial[s][k]) for k,v in m.state_dict().items()) for s,m in reference.items());c.save(c.OUT/f'{phase}_actions.json',actions);c.save(c.OUT/f'{phase}_decisions.json',decisions);c.save(c.OUT/f'{phase}_layout.json',layout);c.save(c.OUT/f'{phase}_complete.json',dict(methods=methods,predictions=manifest,checks=checks,all_models_frozen_during_replay=True,no_GT_runtime=True));c.verify()
if __name__=='__main__':
 import argparse;q=argparse.ArgumentParser();q.add_argument('--phase',choices=['oof','external'],required=True);main(q.parse_args().phase)
