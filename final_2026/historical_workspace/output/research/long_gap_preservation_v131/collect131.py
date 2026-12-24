"""Frozen-source shadow dropout probes. No GT read in feature construction."""
import common131 as c
import numpy as np,pickle,gzip,hashlib,copy,collections
from collect127 import Replica
from features96 import Stream as Recorder
from stream125 import Stream
from features129 import Context
from matching_geometry import hold_observed_size
class Tail(list):
 def __init__(self,items,count):super().__init__(items);self.count=count
 def __len__(self):return self.count
def priority(seq,f,tid,g):return hashlib.sha256(f'{seq}:{f}:{tid}:{g}'.encode()).hexdigest()
def inventory(inp,config):
 fps=inp['fps'];seq=inp['scene'];prev={};groups=collections.defaultdict(list)
 for fr,_ in c.data.parent.data.frames(seq):
  f=fr['frame'];cur={e['track_id']:e for e in fr['events'] if e['stage'] in ['birth','high','confirmation']}
  if f%config['target_stride']==0:
   for tid,e in cur.items():
    if tid not in prev:continue
    for sec in config['gap_seconds']:
     g=int(round(sec*fps));sf=f-g-1
     if sf>=1:groups[g].append(dict(frame=f,source_frame=sf,actual_target_rawID=tid,new_refs=[(f-1,prev[tid]['det_index']),(f,e['det_index'])],gap=g,seconds=sec,priority=priority(seq,f,tid,g)))
  prev=cur
 out=[]
 for g,rr in groups.items():out+=sorted(rr,key=lambda r:r['priority'])[:config['prelabel_cap_per_scene_per_gap']]
 return sorted(out,key=lambda r:(r['frame'],r['gap'],r['actual_target_rawID']))
def build(inp,probe,snaps,d,v):
 f=probe['frame'];fps=inp['fps'];virtual=1000000000+f*10000+probe['new_refs'][-1][1];st=Stream(fps);st.max_source_missed=int(2*fps);ctx=Context(fps);pre=[];pred={}
 for s in snaps:
  tid=s['id'];st.hist[tid]=s['history'];st.birth[tid]=s['birth'];st.gallery[tid]=s['gallery'];ctx.hist[tid]=s['history'];ctx.gallery[tid]=dict(ema=s['gallery']['ema'],high_frame=s['gallery']['high'][-1]['frame']);pre.append(dict(id=tid,box=s['box'],last_seen=probe['source_frame'],confirmed=True,state='lost'))
  kf=copy.deepcopy(s['filter']);before=s['filter'].x.copy()
  for _ in range(f-probe['source_frame']):b=kf.predict()
  assert np.array_equal(s['filter'].x,before);pred[tid]=hold_observed_size(b,s['box'])
 if not pre:return None
 pf,pk=probe['new_refs'][0];z=probe['previous_detection'];u=probe['previous_vector'];st.hist[virtual]=[dict(frame=pf,det_index=pk,box=z[:4],score=float(z[4]),vector=u)];st.birth[virtual]=pf;k=probe['new_refs'][-1][1];fr=dict(frame=f,pre=pre,outputs=np.array([[f,virtual,*d[k,:4],d[k,4]]]),events=[dict(frame=f,track_id=virtual,det_index=k,stage='confirmation')]);hi=dict(ids=list(pred),predictions=np.array(list(pred.values())));qs=st.queries(fr,hi,d,v);assert len(qs)==1
 q=ctx.queries(qs,d,v,f)[0];q.update(scene=inp['scene'],view='probe',gap=probe['gap'],gap_seconds=probe['seconds'],source_frame=probe['source_frame'],actual_target_rawID=probe['actual_target_rawID'],priority=probe['priority'],case=f'{inp["scene"]}:{f}:{probe["actual_target_rawID"]}:{probe["gap"]}',high_refs=[r['high_refs'] for r in q['candidates']]);assert all(ff<=probe['source_frame'] for refs in q['source_refs']+q['high_refs'] for ff,kk in refs)
 return q
def main():
 p=c.verify();assert not (c.OUT/'collection_started.json').exists();c.save(c.OUT/'collection_started.json',dict(GT_read=False));checks=[];files=[]
 for inp in p['inputs']:
  seq=inp['scene'];selected=inventory(inp,p['collection']);wanted=collections.defaultdict(list)
  for r in selected:wanted[r['frame']].append(r)
  with np.load(inp['cache']) as z:dd=z['boxes'].copy();vv=z['reid'].copy();off=z['offsets'].copy()
  rep=Replica(inp['fps']);rec=Recorder(inp['fps']);ctx=Context(inp['fps']);queue={};n=0;empty=0;path=c.OUT/'probe_features'/f'{seq}.pkl.gz';path.parent.mkdir(parents=True,exist_ok=True)
  with gzip.open(path,'wb',compresslevel=2) as h:
   for fr,hi in c.data.parent.data.frames(seq):
    f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];rep.before(f,fr,hi)
    for pr in wanted.get(f,[]):
     pf,pk=pr['new_refs'][0];r=dict(pr,previous_detection=dd[off[pf-1]+pk],previous_vector=vv[off[pf-1]+pk]);q=build(inp,r,queue.get(pr['source_frame'],[]),d,v)
     if q is None:empty+=1
     else:pickle.dump(q,h,protocol=5);n+=1
    rep.after(f,fr['events'],d);rec.step(fr['events'],d,v);ctx.step(fr['events'],d,v);ss=[]
    for tid,r in rep.tracks.items():
     if r['last_seen']!=f or not r['confirmed'] or tid not in rec.gallery or len(rec.gallery[tid]['high'])<2:continue
     ss.append(dict(id=tid,box=r['box'].copy(),filter=copy.deepcopy(r['filter']),birth=rec.birth[tid],history=Tail(ctx.hist[tid][-12:],len(ctx.hist[tid])),gallery=dict(ema=rec.gallery[tid]['ema'].copy(),high=list(rec.gallery[tid]['high']))))
    queue[f]=ss;queue={sf:ss for sf,ss in queue.items() if sf>=f-int(2*inp['fps'])-1}
   assert f==inp['frames']
  files.append(dict(path=str(path),sha256=c.sha(path)));checks.append(dict(scene=seq,frames=f,preselected=len(selected),probes=n,empty_snapshot_pool=empty,KF_predictions_exact=rep.checked,max_KF_error=rep.maxerror,GT_read=False));c.save(c.OUT/'collection_partial.json',dict(checks=checks,files=files));print('COLLECT',checks[-1],flush=True)
 c.save(c.OUT/'feature_lock.json',dict(checks=checks,files=files,GT_read=False,counterfactual_dropout_augmentation=True))
if __name__=='__main__':main()
