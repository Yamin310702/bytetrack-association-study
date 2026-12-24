"""Training-calibrated GT-free screen for teacher-rejected residual overrides."""
import common109 as c
import json,numpy as np,torch,csv,inspect,configparser
from features96 import Stream
import decoder96 as de
from model95 import load as load95
from model108 import load

def configurations(p):
 return {f'g_i{i}_s{j}':dict(IoU_floor=i,scale_bound=j) for i in p['gate_study']['motion_IoU_grid'] for j in p['gate_study']['max_abs_log_scale_grid']}

def main(phase):
 p=c.verify();assert phase in ['gate_train','gate_external'];assert not (c.OUT/f'{phase}_started.json').exists();impl=c.H/'gate109.py';receipt=c.OUT/'gate_implementation_lock.json'
 if phase=='gate_train':assert not receipt.exists();c.save(receipt,dict(path=str(impl),sha256=c.sha(impl),before_training_calibration=True))
 assert c.sha(impl)==json.loads(receipt.read_text())['sha256'];selection=None
 if phase=='gate_external':
  selection=json.loads((c.OUT/'gate_selection.json').read_text());assert c.sha(c.OUT/'gate_selection.json')==json.loads((c.OUT/'gate_selection_lock.json').read_text())['sha256']
 c.save(c.OUT/f'{phase}_started.json',dict(implementation_sha256=c.sha(impl),selection_sha256=c.sha(c.OUT/'gate_selection.json') if selection else None,no_training=True,no_GT_runtime=True));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);seed=p['seed'];spec=next(r for r in c.a.verify()['teacher_models'] if r['seed']==seed);ref=load95(spec['path'])[0];modes=configurations(p) if phase=='gate_train' else ({'selected_gate':selection['configuration']} if selection['enabled'] else {});original=de.assign;ctx={};actions=[];vetoes=[];manifest=[];layout={}
 def hook(reward,allowed):
  loc=inspect.currentframe().f_back.f_locals;qs=loc['queries'];src=loc['sources'];mask=allowed.copy();cfg=ctx['cfg']
  if cfg is not None:
   for i,q in enumerate(qs):
    with torch.inference_mode():s,n=ref(torch.tensor(q['pair'])[None],torch.tensor(q['query'])[None])
    for j,r in enumerate(q['candidates']):
     col=src.index(r['old_ID']);teacher=float(s[0,j])-float(n[0])-spec['bias'];x=q['pair'][j];bound=cfg['scale_bound'];passes=float(x[8])>=cfg['IoU_floor'] and (bound is None or float(np.max(np.abs(x[13:15])))<=bound)
     if teacher<=0 and not passes:
      if mask[i,col] and reward[i,col]>0:vetoes.append(dict(method=ctx['name'],scene=ctx['seq'],frame=ctx['frame'],new_ID=q['new_ID'],old_ID=r['old_ID'],teacher_margin=teacher,reward=float(reward[i,col]),IoU=float(x[8]),max_abs_logscale=float(np.max(np.abs(x[13:15])))))
      mask[i,col]=False
  return original(reward,mask)
 de.assign=hook
 try:
  seqs=p['train_scenes'] if phase=='gate_train' else p['scenes']
  for seq in seqs:
   internal=phase=='gate_train';cachephase='oof' if internal else 'external';model=load(c.a.OUT/'models'/f's{seed}'/(f'oof/{seq}.pt' if internal else 'full.pt'))[0];initial={k:v.clone() for k,v in model.state_dict().items()}
   if internal:info=next(r for r in c.a.a.inputs() if r['sequence']==seq);N=c.a.verify()['train_end'][seq];fps=info['info']['fps']
   else:
    cf=configparser.ConfigParser();cf.read(c.Path(c.a.V96.verify()['data_root'])/'train'/seq/'seqinfo.ini');N=int(cf['Sequence']['seqLength']);fps=float(cf['Sequence']['frameRate'])
   st=Stream(fps);ds={name:de.Decoder({seed:ref if name=='V95' else model},{seed:spec['bias'] if name=='V95' else 0}) for name in ['V95','V108']+list(modes)};rows={name:[] for name in ds}
   with np.load(c.a.cache(cachephase,seq)) as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
   for fr,hi in c.a.frames(cachephase,seq):
    f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];raw=np.asarray(fr['outputs']).reshape(-1,7);qs=st.queries(fr,hi,d,v)
    for name,decoder in ds.items():ctx.update(name=name,cfg=modes.get(name),seq=seq,frame=f);rows[name].extend(de.export(decoder.apply(f,raw,qs)[seed]))
    st.step(fr['events'],d,v)
   assert f==N
   for name,variant in [('V95',f'V95_s{seed}'),('V108',f'new_s{seed}_b0' if internal else f'raw_s{seed}')]:
    old=np.loadtxt(c.a.OUT/f'tracking/{cachephase}/MOT17/trackers/{variant}/data/{seq}.txt',delimiter=',',ndmin=2);assert np.array_equal(old,np.array(rows[name])),(phase,seq,name,'control differs')
   if selection is not None and not selection['enabled']:rows['selected_gate']=rows['V95']
   base=np.array(rows['V108'])
   for name,rr in rows.items():
    arr=np.array(rr);assert arr.shape==base.shape and np.array_equal(arr[:,[0,2,3,4,5,6,7,8,9]],base[:,[0,2,3,4,5,6,7,8,9]]);assert len(np.unique(arr[:,:2],axis=0))==len(arr);path=c.OUT/f'tracking/{phase}/MOT17/trackers/{name}/data/{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
    c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),GT_runtime=False));manifest.append(dict(path=str(path),sha256=c.sha(path)))
   for name,decoder in ds.items():actions.extend(dict(method=name,scene=seq,**r) for r in decoder.actions)
   assert all(torch.equal(v,initial[k]) for k,v in model.state_dict().items());layout[seq]=dict(validation_frames=N,first_original_frame=1);print('GATE REPLAY',phase,seq,'variants',len(rows),flush=True)
 finally:de.assign=original
 c.save(c.OUT/f'{phase}_actions.json',actions);c.save(c.OUT/f'{phase}_vetoes.json',vetoes);c.save(c.OUT/f'{phase}_layout.json',layout);c.save(c.OUT/f'{phase}_complete.json',dict(methods=list(rows),predictions=manifest,V95_V108_controls_exact=True,all_weights_frozen=True,no_GT_runtime=True));c.verify()
if __name__=='__main__':
 import argparse;q=argparse.ArgumentParser();q.add_argument('--phase',required=True,choices=['gate_train','gate_external']);main(q.parse_args().phase)
