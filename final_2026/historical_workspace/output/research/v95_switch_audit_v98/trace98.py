"""Passive replay audit. Current GT is never loaded by this file."""
import common98 as c
import sys,json,csv,configparser,gzip,pickle,inspect
import numpy as np,torch,cv2
from model82 import load as loadbase
from infer82 import letterbox,decode,corrections
from fusion import load as loadrank,scorer
import tracker84 as tracker
from features96 import Stream
from decoder96 import Decoder,snapshot,export
from model95 import load

def main():
 p=c.verify();v=c.parent.parent;vp=v.verify();assert not (c.OUT/'trace_started.json').exists();c.save(c.OUT/'trace_started.json',dict(GT_runtime=False,plan_sha256=c.sha(c.OUT/'plan.json')));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1);base,_=loadbase(vp['checkpoint']);rank,_=loadrank(vp['rank_checkpoint']);fn=scorer(rank);models={r['seed']:load(r['path'])[0] for r in vp['models']};biases={r['seed']:r['bias'] for r in vp['models']};states=[{k:x.clone() for k,x in m.state_dict().items()} for m in [base,rank]+list(models.values())];checks=[];original_assign=tracker.assign;original_match=tracker.match_overlaps;stages=[]
 def record(loc,pairs):
  pool=loc['pool'];indices=loc['indices'];stages.append(dict(stage=loc['stage_name'],minimum=loc['minimum'],ids=[x.id for x in pool],indices=list(indices),overlap=loc['overlap'].copy(),allowed=loc.get('allowed').copy(),reward=loc['reward'].copy() if 'reward' in loc else None,pairs=[(int(i),int(j)) for i,j in pairs],predictions=np.array([loc['predictions'][q.id].copy() for q in pool]),modelmask=loc['modelmask'].copy() if 'modelmask' in loc else None,cos=loc['cos'].copy() if 'cos' in loc else None))
 def assign(reward,allowed):
  pairs=original_assign(reward,allowed);record(inspect.currentframe().f_back.f_locals,pairs);return pairs
 def match(overlap,minimum,assignment):
  pairs=original_match(overlap,minimum,assignment);record(inspect.currentframe().f_back.f_locals,pairs);return pairs
 tracker.assign=assign;tracker.match_overlaps=match
 try:
  for seq in p['selected']:
   root=c.H.parents[1].parent/'data';root=c.parent.parent.a.Path(vp['data_root'])/'train'/seq;cfg=configparser.ConfigParser();cfg.read(root/'seqinfo.ini');N=int(cfg['Sequence']['seqLength']);fps=int(cfg['Sequence']['frameRate']);t=tracker.Tracker(fps,'Learned',fn,max_low_gap=4,gate_mode='baseline');stream=Stream(fps);decoder=Decoder(models,biases);maps={};captured={};rows={m:[] for m in vp['methods']};trace=c.OUT/'traces'/f'{seq}.pkl.gz';trace.parent.mkdir(parents=True,exist_ok=True)
   with np.load(v.OUT/'cache'/f'{seq}.npz') as z:dd=z['boxes'].copy();vv=z['reid'].copy();off=z['offsets'].copy()
   def observe(tt,stage,pool,indices,ov,pred,d,v,reward,allowed):
    if stage=='high':captured['high']=dict(ids=[q.id for q in pool],predictions=np.array([pred[q.id] for q in pool]))
    return reward,allowed
   t.memory_policy=observe
   with gzip.open(trace,'wb',compresslevel=2) as h:
    for f in range(1,N+1):
     image,x,tr=letterbox(root/'img1'/f'{f:08d}.jpg');lo,hi=off[f-1:f+1];d=dd[lo:hi];vec=vv[lo:hi]
     with torch.inference_mode():
      raw=base.detector(x);feature=base.features[0].detach().clone();fresh=decode(raw,tr);assert np.array_equal(fresh,d),(seq,f,'cached detections differ');centres,_=corrections(base,t,maps,feature,tr,fps);pre=[snapshot(q) for q in t.tracks];captured.clear();stages.clear();out=np.asarray(t.update(d,vec,centres)).reshape(-1,7);events=[dict(e) for e in t.events];fr=dict(frame=f,pre=pre,outputs=out,events=events);queries=stream.queries(fr,captured.get('high'),d,vec);aliases_before={s:dict(x) for s,x in decoder.aliases.items()};result=decoder.apply(f,out,queries);rows['V82'].extend(export(out))
      for s,rr in result.items():rows[f'V95_s{s}'].extend(export(rr))
      pickle.dump(dict(frame=f,pre=pre,post=[snapshot(q) for q in t.tracks],outputs=out,events=events,stages=list(stages),queries=queries,aliases_before=aliases_before,aliases_after={s:dict(x) for s,x in decoder.aliases.items()},actual_centres=centres,config=vars(t.config)),h,protocol=5);stream.step(events,d,vec);t.events=[];maps[f]=feature;maps={ff:vv for ff,vv in maps.items() if f-ff<=5}
     if f%100==0:print('FROZEN AUDIT',seq,f,'/',N,flush=True)
   old=json.loads((v.OUT/'decisions'/f'{seq}.json').read_text());assert decoder.actions==old['actions'] and decoder.collisions==old['collisions'] and decoder.decisions==old['decisions']
   for method,rr in rows.items():
    expected=np.loadtxt(v.OUT/'tracking/external/MOT17/trackers'/method/'data'/f'{seq}.txt',delimiter=',',ndmin=2);got=np.asarray(rr);assert got.shape==expected.shape and got.tobytes()==expected.tobytes(),(seq,method,'passive audit changed outputs')
   checks.append(dict(sequence=seq,frames=N,all4_output_arrays_byte_exact=True,actions_decisions_collisions_exact=True,all_YOLO_frames_exact=True,cached_OSNet_unchanged=True,GT_runtime=False,trace=str(trace),trace_sha256=c.sha(trace)));c.save(c.OUT/'trace_checks.json',checks);print('EXACT TRACE COMPLETE',seq,flush=True)
 finally:tracker.assign=original_assign;tracker.match_overlaps=original_match
 assert all(all(torch.equal(x,st[k]) for k,x in m.state_dict().items()) for m,st in zip([base,rank]+list(models.values()),states));c.save(c.OUT/'trace_complete.json',dict(checks=checks,all_weights_buffers_unchanged=True,GT_runtime=False));c.verify()
if __name__=='__main__':main()
