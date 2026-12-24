"""Closed-loop causal replay; no GT imports or labels in model callbacks."""
import common100 as c
import numpy as np,torch,json,csv,configparser,shutil
from model82 import load as loadbase
from infer82 import letterbox,decode,corrections
from fusion import load as loadrank,scorer
from tracker84 import Tracker
from features96 import Stream
from decoder96 import Decoder,snapshot,export
from model95 import load as load95
from model99 import load
from features99 import features

def main(phase):
 p=c.verify();run=json.loads((c.OUT/'run_lock.json').read_text());assert all(c.sha(c.H/f)==h for f,h in run['sources'].items());lock=json.loads((c.OUT/'models_lock.json').read_text());assert not (c.OUT/f'{phase}_started.json').exists()
 for m in lock['models']:
  for r in [m['full']]+m['folds']:assert c.sha(r['path'])==r['sha256']
 if phase=='external':
  selection=json.loads((c.OUT/'selection.json').read_text());assert c.sha(c.OUT/'selection.json')==json.loads((c.OUT/'selection_lock.json').read_text())['sha256']
 else:selection=None
 c.save(c.OUT/f'{phase}_started.json',dict(models_sha256=c.sha(c.OUT/'models_lock.json'),no_GT_runtime=True));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);base,_=loadbase(p['checkpoint']);rank,_=loadrank(p['rank_checkpoint']);fn=scorer(rank);models95={r['seed']:load95(r['path'])[0] for r in p['v95_models']};biases={r['seed']:r['bias'] for r in p['v95_models']};base_states=[{k:v.clone() for k,v in m.state_dict().items()} for m in [base,rank]+list(models95.values())];layout={};checks=[];manifest=[]
 if phase=='oof':inputs=[dict(sequence=i['sequence'],images=c.Path(i['images']),N=p['train_end'][i['sequence']],fps=i['info']['fps'],pattern=6) for i in c.V95.inputs()]
 else:
  inputs=[];vp=c.V96.verify()
  for seq in c.a.verify()['selected']:
   root=c.H.parents[1].parent/'data';root=c.Path(vp['data_root'])/'train'/seq;cfg=configparser.ConfigParser();cfg.read(root/'seqinfo.ini');inputs.append(dict(sequence=seq,images=root/'img1',N=int(cfg['Sequence']['seqLength']),fps=int(cfg['Sequence']['frameRate']),pattern=8))
 methods=[f'V95_s{s}' for s in p['seeds']]+[f'raw_s{s}' for s in p['seeds']]
 if selection is not None:methods +=[f'selected_s{s}' for s in p['seeds']]+[f'V99_s{s}' for s in p['seeds']]
 for inp in inputs:
  seq=inp['sequence'];N=inp['N'];fps=inp['fps'];res={}
  for row in lock['models']:
   path=row['full']['path'] if phase=='external' else next(r['path'] for r in row['folds'] if r['held']==seq);res[row['seed']]=load(path)[0]
  initial_res={s:{k:v.clone() for k,v in m.state_dict().items()} for s,m in res.items()};keys=['base']+p['seeds'];tracks={k:Tracker(fps,'Learned',fn,max_low_gap=4,gate_mode='baseline') for k in keys};streams={k:Stream(fps) for k in keys};decoders={'base':Decoder(models95,biases),**{s:Decoder({s:models95[s]},{s:biases[s]}) for s in p['seeds']}};captured={k:{} for k in keys};stats={s:dict(calls=0,edges=0,max_delta=0.) for s in p['seeds']};rows={m:[] for m in methods};maps={}
  if phase=='oof':fr,st,off,dd,vv=c.load_scene(seq,N)
  else:
   with np.load(c.V96.OUT/'cache'/f'{seq}.npz') as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
  def callback(key):
   def cb(t,stage,pool,indices,ov,pred,d,v,reward,allowed):
    if stage=='high':captured[key]['high']=dict(ids=[q.id for q in pool],predictions=np.array([pred[q.id] for q in pool]))
    if key=='base':return reward,allowed
    pp,qq=features(t,stage,pool,indices,ov,pred,d,v,reward,allowed,streams[key])
    with torch.inference_mode():delta=res[key](torch.tensor(pp),torch.tensor(qq)).numpy()
    stats[key]['calls']+=1;stats[key]['edges']+=int(allowed.sum());stats[key]['max_delta']=max(stats[key]['max_delta'],float(np.abs(delta[allowed]).max()) if allowed.any() else 0.);return reward+delta,allowed
   return cb
  for key in keys:tracks[key].memory_policy=callback(key)
  for f in range(1,N+1):
   image,x,tr=letterbox(inp['images']/f'{f:0{inp["pattern"]}d}.jpg');lo,hi=off[f-1:f+1];d=dd[lo:hi];v=vv[lo:hi]
   with torch.inference_mode():
    raw=base.detector(x);feature=base.features[0].detach().clone();fresh=decode(raw,tr);assert np.array_equal(fresh,d),(seq,f,'detector mismatch')
    for key in keys:
     t=tracks[key];captured[key].clear();centres,_=corrections(base,t,maps,feature,tr,fps);pre=[snapshot(q) for q in t.tracks];out=np.asarray(t.update(d,v,centres)).reshape(-1,7)
     if key=='base' and phase=='oof':assert out.shape==np.asarray(fr[f]['outputs']).reshape(-1,7).shape and out.tobytes()==np.asarray(fr[f]['outputs']).reshape(-1,7).tobytes()
     live=dict(frame=f,pre=pre,outputs=out,events=[dict(e) for e in t.events]);query=streams[key].queries(live,captured[key].get('high'),d,v);result=decoders[key].apply(f,out,query)
     for seed,rr in result.items():rows[f'V95_s{seed}' if key=='base' else f'raw_s{seed}'].extend(export(rr))
     streams[key].step(live['events'],d,v);t.events=[]
    maps[f]=feature;maps={ff:vv for ff,vv in maps.items() if f-ff<=5}
   if f%100==0:print('CLOSED LOOP',phase,seq,f,'/',N,flush=True)
  for seed in p['seeds']:
   ref=c.OUT/'tracking/mining/MOT17/trackers'/f'V95_s{seed}'/'data'/f'{seq}.txt' if phase=='oof' else c.V96.OUT/'tracking/external/MOT17/trackers'/f'V95_s{seed}'/'data'/f'{seq}.txt';expected=np.loadtxt(ref,delimiter=',',ndmin=2);actual=np.asarray(rows[f'V95_s{seed}']);assert expected.shape==actual.shape and expected.tobytes()==actual.tobytes(),(seq,seed,'baseline mismatch')
   if selection is not None:rows[f'selected_s{seed}']=rows[f'raw_s{seed}' if selection[str(seed)]['enabled'] else f'V95_s{seed}']
   assert all(torch.equal(v,initial_res[seed][k]) for k,v in res[seed].state_dict().items())
  for method,rr in rows.items():
   path=c.OUT/'tracking'/phase/'MOT17/trackers'/method/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   if method.startswith('V99_'):
    source=c.old.OUT/'tracking/external/MOT17/trackers'/method.replace('V99_','raw_')/'data'/f'{seq}.txt';shutil.copyfile(source,path);assert c.sha(source)==c.sha(path)
   else:
    with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),GT_runtime=False,same_YOLO=True));manifest.append(dict(path=str(path),sha256=c.sha(path)))
  layout[seq]=dict(validation_frames=N,first_original_frame=1);checks.append(dict(sequence=seq,frames=N,all3_V95_archives_byte_exact=True,all_detections_exact=True,modified_trajectories_use_causal_fresh_motion=True,stats=stats));c.save(c.OUT/f'{phase}_partial.json',checks)
 assert all(all(torch.equal(v,old[k]) for k,v in m.state_dict().items()) for m,old in zip([base,rank]+list(models95.values()),base_states));c.save(c.OUT/f'{phase}_layout.json',layout);c.save(c.OUT/f'{phase}_complete.json',dict(methods=methods,predictions=manifest,checks=checks,all_models_frozen=True,no_GT_runtime=True));c.verify()
if __name__=='__main__':
 import argparse;p=argparse.ArgumentParser();p.add_argument('--phase',choices=['oof','external'],required=True);main(p.parse_args().phase)
