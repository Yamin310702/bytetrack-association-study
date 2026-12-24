"""One fresh frozen V82 extraction on three project TRAIN DanceTrack scenes. No GT."""
import common112 as c
import json,csv,gzip,pickle,time
import numpy as np,torch,cv2
from model82 import load as loadbase
from infer82 import letterbox,decode,encode,corrections
from fusion import load as loadrank,scorer
from tracker84 import Tracker
from model95 import load as load95
from model108 import load as load108
from features96 import Stream
from decoder96 import Decoder,snapshot,export

def main():
 p=c.verify();assert not (c.OUT/'mining_started.json').exists();c.save(c.OUT/'mining_started.json',dict(plan_sha256=c.sha(c.OUT/'plan.json'),no_GT_runtime=True));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1);base,_=loadbase(p['checkpoint']);rank,_=loadrank(p['rank_checkpoint']);fn=scorer(rank);enc=c.module('v112enc',c.ROOT/'neural_recovery_reid/encoder.py');encoder=enc.build();ref=load95(p['reference']['path'])[0];v108=load108(c.base_path('external','unused'))[0];mods=[base,rank,encoder,ref,v108];initial=[{k:v.clone() for k,v in m.state_dict().items()} for m in mods];manifest=[];layout={};checks=[]
 for inp in p['new_inputs']:
  seq=inp['sequence'];N=p['train_end'][seq];fps=inp['info']['fps'];t=Tracker(fps,'Learned',fn,max_low_gap=4,gate_mode='baseline');stream=Stream(fps);ds={'V95':Decoder({c.BASE:ref},{c.BASE:p['reference']['bias']}),'V108':Decoder({c.BASE:v108},{c.BASE:0})};rows={name:[] for name in ['V82','V95','V108']};maps={};high={};chunks=[];vectors=[];offsets=[0];trace=c.OUT/'traces'/f'{seq}.pkl.gz';trace.parent.mkdir(parents=True,exist_ok=True);tic=time.monotonic()
  def cb(tt,stage,pool,indices,ov,pred,d,v,reward,allowed):
   if stage=='high':high.update(ids=[q.id for q in pool],predictions=np.array([pred[q.id] for q in pool]))
   return reward,allowed
  t.memory_policy=cb
  with gzip.open(trace,'wb',compresslevel=2) as h:
   for f in range(1,N+1):
    image,x,tr=letterbox(c.Path(inp['images'])/f'{f:08d}.jpg')
    with torch.inference_mode():
     raw=base.detector(x);feature=base.features[0].detach().clone();d=decode(raw,tr);v=encode(enc,encoder,image,d);centres,_=corrections(base,t,maps,feature,tr,fps);pre=[snapshot(q) for q in t.tracks];high.clear();out=np.asarray(t.update(d,v,centres)).reshape(-1,7);fr=dict(frame=f,pre=pre,outputs=out,events=[dict(e) for e in t.events]);hi=dict(high) if high else None;qq=stream.queries(fr,hi,d,v);rows['V82'].extend(export(out))
     for name,de in ds.items():rows[name].extend(export(de.apply(f,out,qq)[c.BASE]))
     pickle.dump(dict(baseline_frame=fr,baseline_high=hi),h,protocol=5);stream.step(fr['events'],d,v);t.events=[];maps[f]=feature;maps={ff:v for ff,v in maps.items() if f-ff<=5}
    chunks.append(d);vectors.append(v);offsets.append(offsets[-1]+len(d))
    if f%100==0:print('NEW TRAIN EXTRACTION',seq,f,'/',N,'seconds',round(time.monotonic()-tic,1),flush=True)
  cache=c.OUT/'cache'/f'{seq}.npz';cache.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(cache,boxes=np.concatenate(chunks),reid=np.concatenate(vectors),offsets=np.array(offsets))
  for name,rr in rows.items():
   path=c.OUT/f'tracking/mining/MOT17/trackers/{name}/data/{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),no_GT_runtime=True));manifest.append(dict(path=str(path),sha256=c.sha(path)))
  layout[seq]=dict(validation_frames=N,first_original_frame=1);checks.append(dict(scene=seq,frames=N,seconds=time.monotonic()-tic,cache=str(cache),cache_sha256=c.sha(cache),trace=str(trace),trace_sha256=c.sha(trace)));c.save(c.OUT/'mining_partial.json',checks);print('NEW TRAIN SCENE LOCKED',seq,flush=True)
 assert all(all(torch.equal(v,old[k]) for k,v in m.state_dict().items()) for m,old in zip(mods,initial));c.save(c.OUT/'mining_layout.json',layout);c.save(c.OUT/'mining_complete.json',dict(methods=['V82','V95','V108'],predictions=manifest,checks=checks,all_weights_and_buffers_unchanged=True,no_GT_runtime=True));c.verify()
if __name__=='__main__':main()
