import common110 as c
import json,csv,torch,numpy as np,inspect,configparser
from features96 import Stream
from features110 import build
from model95 import load as load95
from model108 import load as load108
from model110 import load
import decoder96 as de

def main(phase):
 p=c.verify();assert not (c.OUT/f'{phase}_started.json').exists();lock=json.loads((c.OUT/'model_lock.json').read_text());assert all(c.sha(r['path'])==r['sha256'] for r in lock['full']+lock['OOF']);sel=None
 if phase=='external':
  sel=json.loads((c.OUT/'selection.json').read_text());assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256']
 c.save(c.OUT/f'{phase}_started.json',dict(model_lock_sha256=c.sha(c.OUT/'model_lock.json'),selection_sha256=c.sha(c.OUT/'selection.json') if sel else None,no_GT_runtime=True));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);teacher=load95(p['reference']['path'])[0];original=de.assign;ctx={};actions=[];collisions=[];vetoes=[];manifest=[];layout={};b=p['base_seed']
 def hook(reward,allowed):
  name=ctx['name'];mode=ctx['mode'];mask=allowed.copy();loc=inspect.currentframe().f_back.f_locals;qs=loc['queries'];sources=loc['sources']
  if mode in ['learned','closed']:
   aug=build(qs,sources,allowed,loc['al'],ctx['base'])
   for i,(q,x) in enumerate(zip(qs,aug)):
    if mode=='learned':
     with torch.inference_mode():s,n=ctx['model'](torch.tensor(x['pair'])[None],torch.tensor(x['query'])[None])
     advantage=s.numpy()[0]-float(n[0])
    else:advantage=np.full(len(q['candidates']),-1e4)
    for j,r in enumerate(q['candidates']):
     col=sources.index(r['old_ID'])
     if x['eligible'][j] and advantage[j]<=ctx['bias']:
      if mask[i,col] and reward[i,col]>0:vetoes.append(dict(method=name,scene=ctx['seq'],frame=ctx['frame'],new_ID=q['new_ID'],old_ID=r['old_ID'],override_advantage=float(advantage[j]),bias=ctx['bias'],V108_reward=float(reward[i,col])))
      mask[i,col]=False
  return original(reward,mask)
 de.assign=hook
 try:
  for seq in p['scenes'] if phase=='oof' else p['selected']:
   base=load108(c.a.OUT/'models'/f's{b}'/('full.pt' if phase=='external' else f'oof/{seq}.pt'))[0];models={s:load(c.OUT/'models'/f's{s}'/('full.pt' if phase=='external' else f'oof/{seq}.pt'))[0] for s in p['seeds']};initial={s:{k:v.clone() for k,v in m.state_dict().items()} for s,m in models.items()};specs={name:dict(mode='none',bias=0,model=None) for name in ['V95','V108']}
   if phase=='oof':
    specs.update(verifier_open=dict(mode='none',bias=0,model=None),verifier_closed=dict(mode='closed',bias=0,model=None))
    for seed in p['seeds']:
     for bias in p['training']['bias_grid']:specs[f'new_s{seed}_b{bias}']=dict(mode='learned',bias=bias,model=models[seed])
   else:
    for seed in p['seeds']:
     specs[f'raw_s{seed}']=dict(mode='learned',bias=0,model=models[seed])
     if sel[str(seed)]['enabled']:specs[f'selected_s{seed}']=dict(mode='learned',bias=sel[str(seed)]['bias'],model=models[seed])
   if phase=='oof':inp=next(r for r in c.a.a.inputs() if r['sequence']==seq);fps=inp['info']['fps'];N=p['train_end'][seq]
   else:
    cf=configparser.ConfigParser();cf.read(c.Path(c.a.V96.verify()['data_root'])/'train'/seq/'seqinfo.ini');fps=float(cf['Sequence']['frameRate']);N=int(cf['Sequence']['seqLength'])
   stream=Stream(fps);ds={name:de.Decoder({b:teacher if name=='V95' else base},{b:p['reference']['bias'] if name=='V95' else 0}) for name in specs};rows={name:[] for name in ds}
   with np.load(c.a.cache(phase,seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
   for fr,hi in c.a.frames(phase,seq):
    f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];raw=np.asarray(fr['outputs']).reshape(-1,7);qs=stream.queries(fr,hi,d,v)
    for name,decoder in ds.items():ctx.update(name=name,seq=seq,frame=f,base=base,**specs[name]);rows[name].extend(de.export(decoder.apply(f,raw,qs)[b]))
    stream.step(fr['events'],d,v)
   assert f==N
   for name,variant in [('V95',f'V95_s{b}'),('V108',f'raw_s{b}' if phase=='external' else f'new_s{b}_b0')]:assert np.array_equal(np.array(rows[name]),np.loadtxt(c.a.OUT/f'tracking/{phase}/MOT17/trackers/{variant}/data/{seq}.txt',delimiter=',',ndmin=2)),(phase,seq,name,'control changed')
   if phase=='oof':assert np.array_equal(rows['verifier_open'],rows['V108'])
   else:
    for seed in p['seeds']:
     if not sel[str(seed)]['enabled']:rows[f'selected_s{seed}']=rows['V95']
   reference=np.array(rows['V108'])
   for name,rr in rows.items():
    arr=np.array(rr);assert arr.shape==reference.shape and np.array_equal(arr[:,[0,2,3,4,5,6,7,8,9]],reference[:,[0,2,3,4,5,6,7,8,9]]);assert len(np.unique(arr[:,:2],axis=0))==len(arr);path=c.OUT/f'tracking/{phase}/MOT17/trackers/{name}/data/{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
    c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),no_GT_runtime=True));manifest.append(dict(path=str(path),sha256=c.sha(path)))
   for name,decoder in ds.items():actions.extend(dict(method=name,scene=seq,**r) for r in decoder.actions);collisions.extend(dict(method=name,scene=seq,**r) for r in decoder.collisions)
   assert all(all(torch.equal(v,initial[s][k]) for k,v in m.state_dict().items()) for s,m in models.items());layout[seq]=dict(validation_frames=N,first_original_frame=1);print('OVERRIDE',phase,seq,'arms',len(rows),flush=True)
 finally:de.assign=original
 c.save(c.OUT/f'{phase}_actions.json',actions);c.save(c.OUT/f'{phase}_collisions.json',collisions);c.save(c.OUT/f'{phase}_vetoes.json',vetoes);c.save(c.OUT/f'{phase}_layout.json',layout);c.save(c.OUT/f'{phase}_complete.json',dict(methods=list(rows),predictions=manifest,all_models_frozen_during_replay=True,V95_V108_controls_exact=True,no_GT_runtime=True));c.verify()
if __name__=='__main__':
 import argparse;q=argparse.ArgumentParser();q.add_argument('--phase',required=True,choices=['oof','external']);main(q.parse_args().phase)
