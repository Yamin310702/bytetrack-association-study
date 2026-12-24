import config as s
from tracker import Tracker
from collect_five import owner
import numpy as np,json,collections

def main():
 s.freeze();inventory=[]
 for phase in ['train','validation']:
  for scene,info in s.split(phase).items():
   out=s.OUT/'audit_groups'/f'{phase}_{scene}.npz';meta=out.with_suffix('.json')
   if meta.exists():
    r=json.loads(meta.read_text());assert s.digest(out)==r['sha256'];inventory.append(r);continue
   cache=s.cache_path(phase,scene);loaded=np.load(cache);z={k:loaded[k] for k in loaded.files};loaded.close();fp=s.OUT/'features'/f'{phase}_{scene}.npz';featuremeta=json.loads(fp.with_suffix('.json').read_text());assert featuremeta['cache_sha256']==s.digest(cache) and featuremeta['feature_sha256']==s.digest(fp);loaded=np.load(fp);features={k:loaded[k] for k in loaded.files};loaded.close();assert np.array_equal(features['offsets'],z['offsets']);gt=np.loadtxt(s.DATA/scene/'gt/gt.txt',delimiter=',',ndmin=2);gts={int(f):gt[gt[:,0]==f] for f in np.unique(gt[:,0])};groups=[];audit=[];skipped=collections.Counter();exports=[]
   def rows(f):return gts.get(info['first_original_frame']+f-1,np.empty((0,9)))
   def observer(frame,stage,pool,indices,pf,qf,mask,prior,allowed,gallery):
    current=rows(frame)
    for i,t in enumerate(pool):
     if len(t.history)<2 or not mask[i].any():skipped['cold_or_no_descriptor_edge']+=1;continue
     ids=[owner(h[1],rows(h[0])) for h in t.history[-2:]]
     if ids[0] is None or ids[0]!=ids[1]:skipped['source_last2_unknown_or_mixed']+=1;continue
     gid=ids[0];when=gallery[t.id][2];gh=[h for h in t.history if h[0]==when];assert len(gh)==1
     if owner(gh[0][1],rows(when))!=gid:skipped['latest_high_gallery_unknown_or_other']+=1;continue
     target=current[(current[:,1]==gid)&(current[:,6]!=0)&(current[:,7]==1)]
     if len(target)!=1:skipped['source_not_annotated_current']+=1;continue
     allj=np.flatnonzero(allowed[i]);owners={int(j):owner(d[indices[j],:4],current) for j in allj};jj=np.flatnonzero(mask[i]);lab=np.array([-1 if owners[int(j)] is None else int(owners[int(j)]==gid) for j in jj],np.int8)
     if not (lab>=0).any():skipped['all_unknown_candidates']+=1;continue
     if not (lab==1).any() and (any(k is None for k in owners.values()) or any(k==gid for k in owners.values())):skipped['no_match_not_proven']+=1;continue
     audit.append(dict(frame=frame,source_GT=gid,history_frames=[h[0] for h in t.history[-2:]],history_boxes=[h[1].tolist() for h in t.history[-2:]],gallery_frame=when,gallery_box=gh[0][1].tolist(),candidate_indices=[int(indices[j]) for j in jj],candidate_boxes=[d[indices[j],:4].tolist() for j in jj],all_gate_boxes=[d[indices[j],:4].tolist() for j in allj],labels=lab.tolist()))
     groups.append(dict(p=pf[i,jj].copy(),q=qf[i].copy(),prior=prior[i,jj].copy().astype(np.float32),labels=lab,meta=[frame,t.id,gid,{'high':0,'low':1,'recovery':2}[stage],frame-t.last_seen]))
   tracker=Tracker(info['fps'],'IoU',observer=observer)
   for f in range(1,info['validation_frames']+1):
    lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=features['reid'][lo:hi];outrows=tracker.update(d,v);exports.extend([[ff,tid,x,y,x2-x,y2-y,score,-1,-1,-1] for ff,tid,x,y,x2,y2,score in outrows])
   if phase=='validation':
    ref=np.loadtxt(s.previous.OUT/'tracking/validation/MOT17/trackers/s20261201_r640_KF/data'/f'{scene}.txt',delimiter=',',ndmin=2);a=np.array(exports,float);assert a.shape==ref.shape and a.tobytes()==ref.tobytes()
   offsets=np.r_[0,np.cumsum([len(g['labels']) for g in groups])];out.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(out,pair=np.concatenate([g['p'] for g in groups]),query=np.stack([g['q'] for g in groups]),prior=np.concatenate([g['prior'] for g in groups]),labels=np.concatenate([g['labels'] for g in groups]),offsets=offsets,meta=np.array([g['meta'] for g in groups],np.int64));original=np.load(s.OUT/'groups'/f'{phase}_{scene}.npz');new=np.load(out);assert all(original[k].shape==new[k].shape and original[k].tobytes()==new[k].tobytes() for k in original.files);import gzip
   with gzip.open(out.with_suffix('.audit.json.gz'),'wt') as handle:json.dump(audit,handle)
   r=dict(phase=phase,scene=scene,groups=len(groups),positive_queries=sum(bool((g['labels']==1).any()) for g in groups),no_match_queries=sum(not bool((g['labels']==1).any()) for g in groups),mixed_identity_queries=sum(bool((g['labels']==1).any() and (g['labels']==0).any()) for g in groups),same_person_duplicate_queries=sum(int((g['labels']==1).sum())>1 for g in groups),unknown_candidate_entries=sum(int((g['labels']<0).sum()) for g in groups),skipped=dict(skipped),GT_sha256=s.digest(s.DATA/scene/'gt/gt.txt'),cache_sha256=s.digest(cache),features_sha256=s.digest(fp),sha256=s.digest(out),path=str(out.relative_to(s.OUT)));s.save(meta,r);inventory.append(r);s.save(s.OUT/'audit_inventory.json',inventory);print('GROUPS COMPLETE',phase,scene,len(groups),r['no_match_queries'],flush=True)
 s.save(s.OUT/'audit_replay_checks.json',dict(GT_only_offline=True,validation_IoU_outputs_exact_V24=True,source_frames_strictly_past=True,unknown_not_negative=True,no_match_requires_all_gate_candidates_known_and_no_positive=True))
if __name__=='__main__':main()
