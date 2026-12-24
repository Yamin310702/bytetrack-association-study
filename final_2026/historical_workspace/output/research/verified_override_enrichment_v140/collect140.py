"""New gap scenarios with GT-free snapshot construction and cached predictions."""
import common140 as c
import numpy as np,pickle,gzip,copy,collections
from collect131 import Replica,Recorder,Context,Stream,Tail,inventory
from matching_geometry import hold_observed_size
def build(inp,probe,snaps,d,v,pred):
 f=probe['frame'];fps=inp['fps'];virtual=1000000000+f*10000+probe['new_refs'][-1][1];st=Stream(fps);st.max_source_missed=int(2*fps);ctx=Context(fps);pre=[]
 for s in snaps:
  tid=s['id'];st.hist[tid]=s['history'];st.birth[tid]=s['birth'];st.gallery[tid]=s['gallery'];ctx.hist[tid]=s['history'];ctx.gallery[tid]=dict(ema=s['gallery']['ema'],high_frame=s['gallery']['high'][-1]['frame']);pre.append(dict(id=tid,box=s['box'],last_seen=probe['source_frame'],confirmed=True,state='lost'))
 if not pre:return None
 pf,pk=probe['new_refs'][0];z=probe['previous_detection'];u=probe['previous_vector'];st.hist[virtual]=[dict(frame=pf,det_index=pk,box=z[:4],score=float(z[4]),vector=u)];st.birth[virtual]=pf;k=probe['new_refs'][-1][1];fr=dict(frame=f,pre=pre,outputs=np.array([[f,virtual,*d[k,:4],d[k,4]]]),events=[dict(frame=f,track_id=virtual,det_index=k,stage='confirmation')]);hi=dict(ids=list(pred),predictions=np.array(list(pred.values())));qs=st.queries(fr,hi,d,v);assert len(qs)==1;q=ctx.queries(qs,d,v,f)[0];q.update(scene=inp['scene'],view='canonical_dropout',gap=probe['gap'],gap_seconds=probe['seconds'],source_frame=probe['source_frame'],actual_target_rawID=probe['actual_target_rawID'],priority=probe['priority'],case=f'{inp["scene"]}:{f}:{probe["actual_target_rawID"]}:{probe["gap"]}',high_refs=[r['high_refs'] for r in q['candidates']]);assert all(ff<=probe['source_frame'] for refs in q['source_refs']+q['high_refs'] for ff,kk in refs);return q
def main():
 p=c.verify();assert not (c.OUT/'collection_started.json').exists();c.save(c.OUT/'collection_started.json',dict(GT_read=False));files=[];checks=[]
 config=dict(target_stride=p['collection']['target_stride'],gap_seconds=p['collection']['new_gap_seconds'],prelabel_cap_per_scene_per_gap=p['collection']['prelabel_cap_per_scene_per_gap'])
 for inp in p['inputs']:
  seq=inp['scene'];wanted=collections.defaultdict(list)
  for r in inventory(inp,config):wanted[r['frame']].append(r)
  with np.load(inp['cache']) as z:dd=z['boxes'].copy();vv=z['reid'].copy();off=z['offsets'].copy()
  rep=Replica(inp['fps']);rec=Recorder(inp['fps']);ctx=Context(inp['fps']);queue={};count=0;empty=0;cached=0;path=c.OUT/'new_features'/f'{seq}.pkl.gz';path.parent.mkdir(exist_ok=True,parents=True)
  with gzip.open(path,'wb',compresslevel=2) as h:
   for fr,hi in c.data.parent.data.frames(seq):
    f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];rep.before(f,fr,hi);pred_cache={}
    for pr in wanted.get(f,[]):
     sf=pr['source_frame'];snaps=queue.get(sf,[])
     if sf not in pred_cache:
      pred={}
      for s in snaps:
       kf=copy.deepcopy(s['filter']);before=s['filter'].x.copy()
       for _ in range(f-sf):box=kf.predict()
       assert np.array_equal(s['filter'].x,before);pred[s['id']]=hold_observed_size(box,s['box'])
      pred_cache[sf]=pred;cached+=1
     pf,pk=pr['new_refs'][0];probe=dict(pr,previous_detection=dd[off[pf-1]+pk],previous_vector=vv[off[pf-1]+pk]);q=build(inp,probe,snaps,d,v,pred_cache[sf])
     if q is None:empty+=1
     else:pickle.dump(q,h,protocol=5);count+=1
    rep.after(f,fr['events'],d);rec.step(fr['events'],d,v);ctx.step(fr['events'],d,v);ss=[]
    for tid,r in rep.tracks.items():
     if r['last_seen']!=f or not r['confirmed'] or tid not in rec.gallery or len(rec.gallery[tid]['high'])<2:continue
     ss.append(dict(id=tid,box=r['box'].copy(),filter=copy.deepcopy(r['filter']),birth=rec.birth[tid],history=Tail(ctx.hist[tid][-12:],len(ctx.hist[tid])),gallery=dict(ema=rec.gallery[tid]['ema'].copy(),high=list(rec.gallery[tid]['high']))))
    queue[f]=ss;queue={sf:ss for sf,ss in queue.items() if sf>=f-int(2*inp['fps'])-1}
  assert f==inp['frames'];files.append(dict(scene=seq,domain='new_gap_inventory',path=str(path),sha256=c.sha(path)));old=c.legacy.OUT/'probe_features'/f'{seq}.pkl.gz';assert c.sha(old)==p['input_hashes'][str(old)];files.append(dict(scene=seq,domain='existing_unlabeled_inventory',path=str(old),sha256=c.sha(old)));checks.append(dict(scene=seq,new_probes=count,empty=empty,prediction_cache_groups=cached,KF_exact_checks=rep.checked,max_KF_error=rep.maxerror,GT_read=False,source_refs_past_only=True));c.save(c.OUT/'collection_partial.json',dict(files=files,checks=checks));print('COLLECT',seq,'new',count,'GT-free scenarios',flush=True)
 c.save(c.OUT/'feature_lock.json',dict(files=files,checks=checks,GT_read=False,before_labels=True,synthetic_not_natural_events=True))
if __name__=='__main__':main()

