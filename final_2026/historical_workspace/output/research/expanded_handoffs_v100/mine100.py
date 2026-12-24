"""Four frozen real trajectories on training scenes. No GT loaded."""
import common100 as c
import numpy as np,torch,json,csv,gzip,pickle
from model82 import load as loadbase
from infer82 import letterbox,decode,corrections
from fusion import load as loadrank,scorer
from tracker84 import Tracker
from features96 import Stream
from decoder96 import Decoder,snapshot,export
from model95 import load as load95
from model99 import load
from features99 import features,assign

def main():
 p=c.verify();assert not (c.OUT/'mining_started.json').exists();c.save(c.OUT/'mining_started.json',dict(protocol_sha256=c.sha(c.OUT/'data_plan.json'),GT_runtime=False));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);base,_=loadbase(p['checkpoint']);rank,_=loadrank(p['rank_checkpoint']);fn=scorer(rank);miners={r['seed']:load(r['path'])[0] for r in p['miners']};oldheads={r['seed']:load95(r['path'])[0] for r in p['v95_models']};biases={r['seed']:r['bias'] for r in p['v95_models']};allmodels=[base,rank]+list(miners.values())+list(oldheads.values());initial=[{k:v.clone() for k,v in m.state_dict().items()} for m in allmodels];methods=['V82']+[f'mine_s{s}' for s in p['seeds']]+[f'V95_s{s}' for s in p['seeds']];checks=[];manifest=[];layout={}
 for inp in c.inputs():
  seq=inp['sequence'];N=p['train_end'][seq];fps=inp['info']['fps'];refs=c.V95.load_scene(seq,c.V95.verify()['prefix_end'][seq])[0];keys=['V82']+p['seeds'];tracks={k:Tracker(fps,'Learned',fn,max_low_gap=4,gate_mode='baseline') for k in keys};streams={k:Stream(fps) for k in keys};decoder=Decoder(oldheads,biases);captured={k:[] for k in keys};high={};maps={};rows={m:[] for m in methods};trace=c.OUT/'mining_traces'/f'{seq}.pkl.gz';trace.parent.mkdir(parents=True,exist_ok=True)
  spec=next(r for r in c.V95.verify()['cache'] if r['scene']==seq)
  with np.load(spec['path']) as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
  def callback(key):
   def cb(t,stage,pool,indices,ov,pred,d,v,reward,allowed):
    pp,qq=features(t,stage,pool,indices,ov,pred,d,v,reward,allowed,streams[key]);executed=reward
    if key!='V82':
     with torch.inference_mode():executed=reward+miners[key](torch.tensor(pp),torch.tensor(qq)).numpy()
    bc=dict(assign(reward,allowed));ec=dict(assign(executed,allowed));rr=[]
    for i,tr in enumerate(pool):
     js=np.flatnonzero(allowed[i])
     if not len(js):continue
     hist=streams[key].gallery.get(tr.id,{}).get('high',[]);rr.append(dict(source=tr.id,high_refs=[(r['frame'],r['det_index']) for r in hist[-2:]],pair=pp[i,js].copy(),query=qq[i].copy(),teacher=reward[i,js].astype(np.float32),det_indices=[indices[j] for j in js],base_selected=indices[bc[i]] if i in bc else None,executed_selected=indices[ec[i]] if i in ec else None))
    captured[key].append(dict(stage=stage,rows=rr))
    if key=='V82' and stage=='high':high.update(ids=[q.id for q in pool],predictions=np.array([pred[q.id] for q in pool]))
    return executed,allowed
   return cb
  for key in keys:tracks[key].memory_policy=callback(key)
  with gzip.open(trace,'wb',compresslevel=2) as h:
   for f in range(1,N+1):
    image,x,tr=letterbox(c.Path(inp['images'])/f'{f:06d}.jpg');lo,hi=off[f-1:f+1];d=dd[lo:hi];v=vv[lo:hi];record=dict(frame=f,generators={})
    with torch.inference_mode():
     raw=base.detector(x);feature=base.features[0].detach().clone();assert np.array_equal(decode(raw,tr),d),(seq,f,'detections differ');high.clear()
     for key in keys:
      t=tracks[key];captured[key].clear();centres,_=corrections(base,t,maps,feature,tr,fps);pre=[snapshot(q) for q in t.tracks];out=np.asarray(t.update(d,v,centres)).reshape(-1,7);events=[dict(e) for e in t.events];name='V82' if key=='V82' else f'mine_s{key}';rows[name].extend(export(out));record['generators'][name]=list(captured[key])
      if key=='V82':
       if f in refs:assert out.shape==np.asarray(refs[f]['outputs']).reshape(-1,7).shape and out.tobytes()==np.asarray(refs[f]['outputs']).reshape(-1,7).tobytes()
       fr=dict(frame=f,pre=pre,outputs=out,events=events,actual_centres=centres);record['baseline_frame']=fr;record['baseline_high']=dict(high) if high else None;queries=streams[key].queries(fr,dict(high) if high else None,d,v)
       for s,oo in decoder.apply(f,out,queries).items():rows[f'V95_s{s}'].extend(export(oo))
      streams[key].step(events,d,v);t.events=[]
     maps[f]=feature;maps={ff:vv for ff,vv in maps.items() if f-ff<=5}
    pickle.dump(record,h,protocol=5)
    if f%100==0:print('TRAIN REAL MINING',seq,f,'/',N,flush=True)
  for method,rr in rows.items():
   path=c.OUT/'tracking/mining/MOT17/trackers'/method/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as fh:csv.writer(fh).writerows(rr)
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),GT_runtime=False));manifest.append(dict(path=str(path),sha256=c.sha(path)))
  checks.append(dict(sequence=seq,frames=N,all_detections_exact=True,baseline_known_prefix_exact=True,GT_runtime=False,trace=str(trace),trace_sha256=c.sha(trace)));layout[seq]=dict(validation_frames=N,first_original_frame=1);c.save(c.OUT/'mining_partial.json',checks)
 assert all(all(torch.equal(v,old[k]) for k,v in m.state_dict().items()) for m,old in zip(allmodels,initial));c.save(c.OUT/'mining_layout.json',layout);c.save(c.OUT/'mining_complete.json',dict(methods=methods,predictions=manifest,checks=checks,weights_buffers_unchanged=True));c.verify()
if __name__=='__main__':main()
