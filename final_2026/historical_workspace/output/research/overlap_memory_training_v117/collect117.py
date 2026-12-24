"""Training-only conservative labels; source writes unchanged; GT never used online."""
import common117 as c
import numpy as np,pickle,json,collections,hashlib
from features96 import Stream
from bank114 import Bank
from read116 import ReadFlags
def main():
 p=c.verify();assert not(c.OUT/'collection_started.json').exists();c.save(c.OUT/'collection_started.json',dict(plan_sha256=c.sha(c.OUT/'plan.json')));old=pickle.load((c.parent.OUT/'natural.pkl').open('rb'));ids={(r['scene'],r['frame'],r['new_ID']):r for r in old};original_aux=pickle.load((c.parent.OUT/'views.pkl').open('rb'));assert len(original_aux)==2560;existing={r['case'] for r in original_aux};owner=c.module('owner117',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;vectors,starts,desc=c.parent.library();z=np.load(c.parent.OUT/'observation_labels.npz');owners=z['owners'].copy();obsframe=z['frames'].copy();natural=[];added=[];per=[];readiness=collections.Counter();candidates=[]
 for inp in c.parent.inputs():
  seq=inp['sequence'];fps=inp['info']['fps'];N=p['train_end'][seq];ent=next(x for x in desc if x['scene']==seq);off=ent['off'];dd=ent['boxes'];vv=vectors[starts[seq]:starts[seq]+len(dd)];gg=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gt={f:gg[gg[:,0]==f] for f in range(1,N+1)};st=Stream(fps);bank=Bank(fps,8,.3);read=ReadFlags();memo={};quality_refs={};local=[];stats=collections.Counter()
  def ix(ref):f,k=ref;return starts[seq]+int(off[f-1])+int(k)
  def own(ref):
   f,k=ref;idx=ix(ref)
   if idx not in memo:
    v=owner(dd[off[f-1]+k,:4],gt[f]);memo[idx]=-1 if v is None else int(v)
    if owners[idx]>=0:assert owners[idx]==memo[idx]
    owners[idx]=memo[idx];obsframe[idx]=f
   return memo[idx]
  def memory(tid,f):
   hh=sorted(bank.entries.get(tid,[]),key=lambda z:z['frame']);assert all(x['frame']<f for x in hh);mi=np.full(8,-1,np.int32);meta=np.zeros((8,2),np.float32)
   for j,z in enumerate(hh):mi[j]=ix((z['frame'],z['det_index']));own((z['frame'],z['det_index']));meta[j]=[z['quality'],min((f-z['frame'])/fps,10.)]
   return mi,meta
  for fr,hi in c.parent.frames(seq):
   f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];qs=st.queries(fr,hi,d,v);ctx=read.enrich(qs,st,bank,d,v,f);readok=read.quality(d);_,_,ov=bank.quality(d)
   for q,ctxrow in zip(qs,ctx):
    r=ids[seq,f,q['new_ID']];assert np.array_equal(q['pair'],r['pair']) and np.array_equal(q['query'],r['query']) and [x['old_ID'] for x in q['candidates']]==r['candidate_IDs'];mi=np.full((len(q['candidates']),8),-1,np.int32);meta=np.zeros((len(q['candidates']),8,2),np.float32)
    for j,src in enumerate(q['candidates']):
     if ctxrow['mask'][j].any():mi[j],meta[j]=memory(src['old_ID'],f);assert np.array_equal(vectors[mi[j,mi[j]>=0]],ctxrow['memory'][j,ctxrow['mask'][j]])
    cur=np.array([ix(ref) for ref in q['new_refs']],np.int32);who=[own(ref) for ref in q['new_refs']];target=who[0] if who[0]>=0 and who[0]==who[1] else -1;slot=np.full(mi.shape,-1,np.int8);valid=mi>=0;known=valid&(owners[np.maximum(mi,0)]>=0)
    if target>=0:slot[known]=(owners[np.maximum(mi,0)][known]==target).astype(np.int8)
    natural.append(dict(r,memory=mi,meta=meta,current=cur,slot_labels=slot,target_GT=target));stats['natural_queries']+=1
    for j in np.flatnonzero(r['allowed']):
     kind='positive' if r['labels'][j]==1 else 'negative' if r['labels'][j]==0 else 'unknown';readiness['eligible_'+kind]+=1;readiness['ready_'+kind]+=int(valid[j].any())
   if f%5==0:
    live={x['id'] for x in fr['pre']}|{ev['track_id'] for ev in fr['events']}
    for ev in fr['events']:
     k=ev['det_index'];tid=ev['track_id'];hist=st.hist[tid]
     if ev['stage'] not in ['high','confirmation'] or not readok[k] or not hist or hist[-1]['frame']!=f-1 or np.linalg.norm(v[k])==0:continue
     prior=hist[-1];prev=(prior['frame'],prior['det_index']);oldq=quality_refs.get(prev)
     if oldq is None or not oldq['ok'] or np.linalg.norm(prior['vector'])==0:continue
     target=own((f,k));previous_owner=own(prev)
     if target<0 or previous_owner!=target:stats['unknown_or_changed_target_excluded']+=1;continue
     overlap=bool(ov[k]>.3 or oldq['overlap']>.3);pool=[]
     for oldid in sorted(live):
      hh=bank.entries.get(oldid,[])
      if len(hh)<2:continue
      mi,meta=memory(oldid,f);values=owners[np.maximum(mi,0)];valid=mi>=0;slot=np.full(8,-1,np.int8);known=valid&(values>=0);slot[known]=(values[known]==target).astype(np.int8);y=1 if (slot==1).any() else 0 if np.all(slot[valid]==0) else -1
      if y<0:continue
      proto=np.stack([x['vector'] for x in hh]).mean(0);proto/=max(np.linalg.norm(proto),1e-12);sim=float(proto@v[k]);pool.append((sim,oldid,mi,meta,slot,y))
     positives=sorted([z for z in pool if z[-1]==1],key=lambda x:(-x[0],x[1]))[:1] if overlap else [];negatives=sorted([z for z in pool if z[-1]==0],key=lambda x:(-x[0],x[1]))[:2]
     for sim,oldid,mi,meta,slot,y in positives+negatives:
      key=f'{seq}:{f}:{k}:{oldid}';stratum='overlap_positive' if y==1 else 'overlap_hard_negative' if overlap else 'clear_hard_negative';stats['raw_'+stratum]+=1
      if key in existing:stats['original_aux_duplicate_skipped']+=1;continue
      local.append(dict(scene=seq,fps=fps,frame=f,case=key,memory=mi,meta=meta,current=np.array([ix(prev),ix((f,k))],np.int32),slot_labels=slot,label=y,target_GT=target,source_native_ID=oldid,stratum=stratum,target_overlaps=[float(oldq['overlap']),float(ov[k])],raw_cosine=sim,current_refs=[prev,(f,k)]))
   st.step(fr['events'],d,v);bank.step(fr['events'],d,v,f);read.step(fr['events'],d,f);quality_refs={(f,k):dict(ok=bool(readok[k]),overlap=float(ov[k])) for k in range(len(d))}
  selected=[]
  for name in p['collection']['new_strata']:selected+=sorted([r for r in local if r['stratum']==name],key=lambda r:hashlib.sha256(r['case'].encode()).digest())[:128]
  added+=selected;per.append(dict(scene=seq,frames=N,**dict(stats),added_by_stratum=dict(collections.Counter(r['stratum'] for r in selected)),added=len(selected)));print('V117 COLLECT',seq,'new groups',len(selected),per[-1]['added_by_stratum'],flush=True)
 assert len(natural)==635 and readiness['ready_positive']==31;assert added and any(r['stratum']=='overlap_positive' for r in added) and any(r['label']==0 for r in added)
 aux=original_aux+added;assert len({r['case'] for r in aux})==len(aux)
 for name,rows in [('natural',natural),('views',aux),('new_views',added)]:
  with (c.OUT/f'{name}.pkl').open('wb') as h:pickle.dump(rows,h,pickle.HIGHEST_PROTOCOL)
 np.savez_compressed(c.OUT/'observation_labels.npz',owners=owners,frames=obsframe);c.save(c.OUT/'data_lock.json',dict(natural_sha256=c.sha(c.OUT/'natural.pkl'),views_sha256=c.sha(c.OUT/'views.pkl'),new_views_sha256=c.sha(c.OUT/'new_views.pkl'),labels_sha256=c.sha(c.OUT/'observation_labels.npz'),natural_queries=len(natural),original_views=len(original_aux),new_views=len(added),views=len(aux),new_by_stratum=dict(collections.Counter(r['stratum'] for r in added)),new_positive=sum(r['label']==1 for r in added),new_negative=sum(r['label']==0 for r in added),readiness=dict(readiness),per_scene=per,training_only=True,unknown_not_negative=True,source_writer_unchanged=True,all_memory_strictly_past=True,no_synthetic_target_crops=True));c.verify()
if __name__=='__main__':main()
