"""Passive frozen V100 trace; no GT or loss-case file opened."""
import common101 as c
import numpy as np,torch,json,configparser,gzip,pickle,inspect
from model82 import load as loadbase
from infer82 import letterbox,decode,corrections
from fusion import load as loadrank,scorer
import tracker84 as tracker
from features96 import Stream
from decoder96 import Decoder,snapshot,export
from model95 import load as load95
from model99 import load
from features99 import features

def main():
 p=c.verify();assert not (c.OUT/'trace_started.json').exists();c.save(c.OUT/'trace_started.json',dict(GT_runtime=False));torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);base,_=loadbase(p['checkpoint']);rank,_=loadrank(p['rank_checkpoint']);fn=scorer(rank);res={r['seed']:load(r['full']['path'])[0] for r in p['models']};heads={r['seed']:load95(r['path'])[0] for r in p['v95_models']};biases={r['seed']:r['bias'] for r in p['v95_models']};allmodels=[base,rank]+list(res.values())+list(heads.values());initial=[{k:v.clone() for k,v in m.state_dict().items()} for m in allmodels];original_assign=tracker.assign;original_match=tracker.match_overlaps;context={};stages={};before={};checks=[]
 def record(loc,pairs):
  key=context['key'];name=loc['stage_name'];pool=loc['pool'];stages[key].append(dict(stage=name,minimum=loc['minimum'],ids=[t.id for t in pool],indices=list(loc['indices']),overlap=loc['overlap'].copy(),allowed=loc['allowed'].copy(),reward=loc['reward'].copy() if 'reward' in loc else None,base_reward=before.get((key,name)),pairs=[(int(i),int(j)) for i,j in pairs],predictions=np.array([loc['predictions'][t.id] for t in pool])))
 def assign(reward,allowed):
  pairs=original_assign(reward,allowed);record(inspect.currentframe().f_back.f_locals,pairs);return pairs
 def match(overlap,minimum,method):
  pairs=original_match(overlap,minimum,method);record(inspect.currentframe().f_back.f_locals,pairs);return pairs
 tracker.assign=assign;tracker.match_overlaps=match
 try:
  root=c.Path(c.V96.verify()['data_root'])/'train'
  for seq in p['selected']:
   cfg=configparser.ConfigParser();cfg.read(root/seq/'seqinfo.ini');N=int(cfg['Sequence']['seqLength']);fps=int(cfg['Sequence']['frameRate']);keys=['base']+p['seeds'];ts={k:tracker.Tracker(fps,'Learned',fn,max_low_gap=4,gate_mode='baseline') for k in keys};streams={k:Stream(fps) for k in keys};decoders={'base':Decoder(heads,biases),**{s:Decoder({s:heads[s]},{s:biases[s]}) for s in p['seeds']}};captured={k:{} for k in keys};stages={k:[] for k in keys};rows={f'{a}_s{s}':[] for a in ['V95','raw'] for s in p['seeds']};maps={};trace=c.OUT/'traces'/f'{seq}.pkl.gz';trace.parent.mkdir(parents=True,exist_ok=True)
   with np.load(c.V96.OUT/'cache'/f'{seq}.npz') as z:off=z['offsets'].copy();dd=z['boxes'].copy();vv=z['reid'].copy()
   def callback(key):
    def cb(t,stage,pool,indices,ov,pred,d,v,reward,allowed):
     before[key,stage]=reward.copy()
     if stage=='high':captured[key]['high']=dict(ids=[q.id for q in pool],predictions=np.array([pred[q.id] for q in pool]))
     if key=='base':return reward,allowed
     pp,qq=features(t,stage,pool,indices,ov,pred,d,v,reward,allowed,streams[key])
     with torch.inference_mode():delta=res[key](torch.tensor(pp),torch.tensor(qq)).numpy()
     return reward+delta,allowed
    return cb
   for key in keys:ts[key].memory_policy=callback(key)
   with gzip.open(trace,'wb',compresslevel=2) as h:
    for f in range(1,N+1):
     im,x,tr=letterbox(root/seq/'img1'/f'{f:08d}.jpg');lo,hi=off[f-1:f+1];d=dd[lo:hi];v=vv[lo:hi];fr=dict(frame=f,methods={});before.clear()
     with torch.inference_mode():
      raw=base.detector(x);feature=base.features[0].detach().clone();assert np.array_equal(decode(raw,tr),d)
      for key in keys:
       context['key']=key;t=ts[key];stages[key].clear();captured[key].clear();centres,_=corrections(base,t,maps,feature,tr,fps);pre=[snapshot(q) for q in t.tracks];out=np.asarray(t.update(d,v,centres)).reshape(-1,7);events=[dict(e) for e in t.events];live=dict(frame=f,pre=pre,outputs=out,events=events);q=streams[key].queries(live,captured[key].get('high'),d,v);result=decoders[key].apply(f,out,q)
       for s,rr in result.items():rows[f'{"V95" if key=="base" else "raw"}_s{s}'].extend(export(rr))
       fr['methods'][key]=dict(pre=pre,post=[snapshot(q) for q in t.tracks],outputs=out,decoded=result,events=events,stages=list(stages[key]),config=vars(t.config));streams[key].step(events,d,v);t.events=[]
      maps[f]=feature;maps={ff:vv for ff,vv in maps.items() if f-ff<=5}
     pickle.dump(fr,h,protocol=5)
     if f%100==0:print('EXACT FN AUDIT',seq,f,'/',N,flush=True)
   for method,rr in rows.items():
    target=c.a.OUT/'tracking/external/MOT17/trackers'/method/'data'/f'{seq}.txt';expected=np.loadtxt(target,delimiter=',',ndmin=2);actual=np.asarray(rr);assert actual.shape==expected.shape and actual.tobytes()==expected.tobytes(),(seq,method,'audit changes predictions')
   checks.append(dict(sequence=seq,frames=N,all6_outputs_byte_exact=True,trace=str(trace),trace_sha256=c.sha(trace),GT_runtime=False));c.save(c.OUT/'trace_checks.json',checks)
 finally:tracker.assign=original_assign;tracker.match_overlaps=original_match
 assert all(all(torch.equal(v,old[k]) for k,v in m.state_dict().items()) for m,old in zip(allmodels,initial));c.save(c.OUT/'trace_complete.json',dict(checks=checks,all_weights_buffers_unchanged=True));c.verify()
if __name__=='__main__':main()
