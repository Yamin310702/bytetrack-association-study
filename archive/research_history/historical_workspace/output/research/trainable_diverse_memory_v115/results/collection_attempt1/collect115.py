import common115 as c
import numpy as np,pickle,json,collections,hashlib
from features96 import Stream
from bank114 import Bank

def main():
 p=c.verify();assert not (c.OUT/'data_lock.json').exists();original=pickle.load((c.data.OUT/'identity_examples.pkl').open('rb'));ids={(r['scene'],r['frame'],r['new_ID']):r for r in original};owner=c.module('owner115',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;vectors,starts,desc=c.library();natural=[];aux=[];owners=np.full(len(vectors),-1,np.int32);obs_frame=np.zeros(len(vectors),np.int32);per=[];allrefs=[]
 for inp in c.inputs():
  seq=inp['sequence'];fps=inp['info']['fps'];N=p['train_end'][seq];entry=next(r for r in desc if r['scene']==seq);off=entry['off'];dd=entry['boxes'];vv=vectors[starts[seq]:starts[seq]+len(dd)];gg=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gt={f:gg[gg[:,0]==f] for f in range(1,N+1)};stream=Stream(fps);bank=Bank(fps,**{k:p['bank'][k] for k in ['capacity','overlap_limit']});memo={};localaux=[];count=0
  def ix(ref):f,k=ref;return starts[seq]+int(off[f-1])+int(k)
  def own(ref):
   f,k=ref;idx=ix(ref)
   if idx not in memo:
    v=owner(dd[off[f-1]+k,:4],gt[f]);memo[idx]=-1 if v is None else int(v);owners[idx]=memo[idx];obs_frame[idx]=f
   return memo[idx]
  def memory(tid,f):
   hh=sorted(bank.entries.get(tid,[]),key=lambda z:z['frame']);assert all(z['frame']<f for z in hh);mi=np.full(8,-1,np.int32);meta=np.zeros((8,2),np.float32)
   for k,z in enumerate(hh):mi[k]=ix((z['frame'],z['det_index']));own((z['frame'],z['det_index']));meta[k]=[z['quality'],min((f-z['frame'])/fps,10.)]
   return mi,meta
  for fr,hi in c.frames(seq):
   f=fr['frame'];d=dd[off[f-1]:off[f]];v=vv[off[f-1]:off[f]];qs=stream.queries(fr,hi,d,v);ok,quality,ov=bank.quality(d)
   for q in qs:
    old=ids[seq,f,q['new_ID']];assert np.array_equal(q['pair'],old['pair']) and np.array_equal(q['query'],old['query']) and [r['old_ID'] for r in q['candidates']]==old['candidate_IDs'];K=len(q['candidates']);mi=np.full((K,8),-1,np.int32);meta=np.zeros((K,8,2),np.float32);targetok=all(bank.good.get(tuple(ref),bool(ok[ref[1]]) if ref[0]==f else False) for ref in q['new_refs'])
    for j,src in enumerate(q['candidates']):
     if src['allowed'] and targetok and len(bank.entries.get(src['old_ID'],[]))>=2:mi[j],meta[j]=memory(src['old_ID'],f)
    cur=np.array([ix(r) for r in q['new_refs']],np.int32);newown=[own(r) for r in q['new_refs']];target=newown[0] if newown[0]>=0 and newown[0]==newown[1] else -1;slot=np.full(mi.shape,-1,np.int8)
    if target>=0:
     mask=mi>=0;values=owners[np.maximum(mi,0)];known=mask&(values>=0);slot[known]=(values[known]==target).astype(np.int8)
    natural.append(dict(scene=seq,fps=fps,frame=f,case=old['case'],new_ID=q['new_ID'],candidate_IDs=old['candidate_IDs'],pair=q['pair'],query=q['query'],allowed=q['allowed'],labels=np.asarray(old['labels'],np.int8),memory=mi,meta=meta,current=cur,slot_labels=slot,target_GT=target,new_refs=q['new_refs'],source_refs=old['source_refs']));count+=1
   if f%p['training']['aux_stride']==0:
    live={r['id'] for r in fr['pre']}|{ev['track_id'] for ev in fr['events']}
    for ev in fr['events']:
     k=ev['det_index'];tid=ev['track_id']
     if ev['stage'] not in ['high','confirmation'] or not ok[k] or np.linalg.norm(v[k])==0:continue
     target=own((f,k))
     if target<0:continue
     candidates=[]
     for oldid in live:
      hh=bank.entries.get(oldid,[])
      if len(hh)<2:continue
      proto=np.stack([z['vector'] for z in hh]).mean(0);proto/=max(np.linalg.norm(proto),1e-12);candidates.append((float(proto@v[k]),oldid))
     chosen=([tid] if len(bank.entries.get(tid,[]))>=2 else [])+[oldid for _,oldid in sorted(candidates,reverse=True) if oldid!=tid][:2]
     for oldid in chosen:
      mi,meta=memory(oldid,f);vals=owners[np.maximum(mi,0)];slot=np.full(8,-1,np.int8);known=(mi>=0)&(vals>=0);slot[known]=(vals[known]==target).astype(np.int8);y=1 if (slot==1).any() else 0 if (mi>=0).any() and np.all(slot[mi>=0]==0) else -1
      if y<0:continue
      key=f'{seq}:{f}:{k}:{oldid}';localaux.append(dict(scene=seq,fps=fps,frame=f,case=key,memory=mi,meta=meta,current=np.array([ix((f,k)),ix((f,k))],np.int32),slot_labels=slot,label=y,target_GT=target,source_native_ID=oldid))
   stream.step(fr['events'],d,v);bank.step(fr['events'],d,v,f)
  chosen=sorted(localaux,key=lambda r:hashlib.sha256(r['case'].encode()).digest())[:p['training']['aux_per_scene_cap']];aux+=chosen;per.append(dict(scene=seq,frames=N,natural_queries=count,natural_ready_pairs=sum(int((r['memory'][:,0]>=0).sum()) for r in natural if r['scene']==seq),view_groups_raw=len(localaux),view_groups_retained=len(chosen),view_positive=sum(r['label']==1 for r in chosen),view_negative=sum(r['label']==0 for r in chosen),distinct_GT_in_view_groups=len({r['target_GT'] for r in chosen})));print('V115 COLLECT',per[-1],flush=True)
 assert len(natural)==len(original)==635
 for name,rows in [('natural',natural),('views',aux)]:
  with (c.OUT/f'{name}.pkl').open('wb') as h:pickle.dump(rows,h,pickle.HIGHEST_PROTOCOL)
 np.savez_compressed(c.OUT/'observation_labels.npz',owners=owners,frames=obs_frame)
 c.save(c.OUT/'library_layout.json',dict(starts=starts,total_detections=len(vectors),cache_vectors_unchanged=True));c.save(c.OUT/'data_lock.json',dict(natural_sha256=c.sha(c.OUT/'natural.pkl'),views_sha256=c.sha(c.OUT/'views.pkl'),labels_sha256=c.sha(c.OUT/'observation_labels.npz'),natural_queries=len(natural),views=len(aux),per_scene=per,no_orientation_labels=True,orientation_classes_not_invented=True,all_memory_strictly_past=True,original_natural_features_labels_preserved=True,no_comparison_data_in_training=True));c.verify()
if __name__=='__main__':main()
