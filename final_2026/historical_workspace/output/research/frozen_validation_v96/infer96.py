"""Single GT-free frozen forward; all predictions locked before evaluation."""
import common96 as c
import json,csv,configparser,time
import numpy as np,torch,cv2
from model82 import load as loadbase
from infer82 import letterbox,decode,encode,corrections
from fusion import load as loadrank,scorer
from tracker84 import Tracker
from model95 import load
from features96 import Stream
from decoder96 import Decoder,snapshot,export

def main():
 p=c.verify();receipt=json.loads((c.OUT/'extraction_complete.json').read_text());assert receipt['selected']==p['selected'];assert not (c.OUT/'forward_started.json').exists();c.save(c.OUT/'forward_started.json',dict(plan_sha256=c.sha(c.OUT/'plan.json'),GT_access=False));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1)
 base,_=loadbase(p['checkpoint']);rank,_=loadrank(p['rank_checkpoint']);fn=scorer(rank);enc=c.module('v96_encoder',c.ROOT/'neural_recovery_reid/encoder.py');encoder=enc.build();models={r['seed']:load(r['path'])[0] for r in p['models']};biases={r['seed']:r['bias'] for r in p['models']};allmodels=[base,rank,encoder]+list(models.values());states=[{k:v.clone() for k,v in m.state_dict().items()} for m in allmodels];layout={};completed=[];start=time.monotonic()
 for seq in p['selected']:
  root=c.a.Path(p['data_root'])/'train'/seq;cfg=configparser.ConfigParser();cfg.read(root/'seqinfo.ini');N=int(cfg['Sequence']['seqLength']);fps=float(cfg['Sequence']['frameRate']);images=sorted((root/'img1').glob('*.jpg'));assert len(images)==N and [int(x.stem) for x in images]==list(range(1,N+1));t=Tracker(fps,'Learned',fn,max_low_gap=4,gate_mode='baseline');stream=Stream(fps);decoder=Decoder(models,biases);maps={};rows={k:[] for k in p['methods']};captured={};chunks=[];vectors=[];offsets=[0];tic=time.monotonic()
  def observe(tt,stage,pool,indices,ov,pred,d,v,reward,allowed):
   if stage=='high':captured['high']=dict(ids=[q.id for q in pool],predictions=np.array([pred[q.id] for q in pool]))
   return reward,allowed
  t.memory_policy=observe
  for f,path in enumerate(images,1):
   image,x,tr=letterbox(path)
   with torch.inference_mode():
    raw=base.detector(x);feature=base.features[0].detach().clone();d=decode(raw,tr);v=encode(enc,encoder,image,d);centres,_=corrections(base,t,maps,feature,tr,fps);pre=[snapshot(q) for q in t.tracks];captured.clear();out=np.asarray(t.update(d,v,centres)).reshape(-1,7);live=dict(frame=f,pre=pre,outputs=out,events=[dict(e) for e in t.events]);queries=stream.queries(live,captured.get('high'),d,v);result=decoder.apply(f,out,queries);rows['V82'].extend(export(out))
    for s,rr in result.items():rows[f'V95_s{s}'].extend(export(rr))
    stream.step(live['events'],d,v);t.events=[];maps[f]=feature;maps={ff:vv for ff,vv in maps.items() if f-ff<=5}
   chunks.append(d);vectors.append(v);offsets.append(offsets[-1]+len(d))
   if f%100==0:print('FORWARD',seq,f,'/',N,flush=True)
  cache=c.OUT/'cache'/f'{seq}.npz';cache.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(cache,boxes=np.concatenate(chunks),reid=np.concatenate(vectors),offsets=np.array(offsets));files=[]
  for method,rr in rows.items():
   path=c.OUT/'tracking/external/MOT17/trackers'/method/'data'/f'{seq}.txt';path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('w',newline='') as h:csv.writer(h).writerows(rr)
   c.save(path.with_suffix('.json'),dict(prediction_sha256=c.sha(path),GT_runtime=False,shared_detections=True,plan_sha256=c.sha(c.OUT/'plan.json')));files.append(dict(path=str(path),sha256=c.sha(path)))
  c.save(c.OUT/'decisions'/f'{seq}.json',dict(actions=decoder.actions,decisions=decoder.decisions,collisions=decoder.collisions));layout[seq]=dict(validation_frames=N,first_original_frame=1);completed.append(dict(sequence=seq,frames=N,files=files,seconds=time.monotonic()-tic));c.save(c.OUT/'partial_forward.json',completed);print('SCENE COMPLETE',seq,N,flush=True)
 assert all(all(torch.equal(v,initial[k]) for k,v in m.state_dict().items()) for m,initial in zip(allmodels,states));c.save(c.OUT/'layout.json',layout);c.save(c.OUT/'forward_complete.json',dict(selected=p['selected'],completed=completed,all_weights_and_buffers_unchanged=True,GT_runtime=False,seconds=time.monotonic()-start));c.verify();print('ALL PREDICTIONS LOCKED',flush=True)
if __name__=='__main__':main()
