"""NumPy2/SciPy diagnostic alignment; not official MOT metrics."""
import common as c
import json,argparse,collections,bisect
import numpy as np
from scipy.optimize import linear_sum_assignment
from labels import owner

def iou(a,b):
 a=np.asarray(a,float).reshape(-1,4);b=np.asarray(b,float).reshape(-1,4);inter=np.maximum(np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]),0).prod(2);union=np.maximum(a[:,2:]-a[:,:2],0).prod(1)[:,None]+np.maximum(b[:,2:]-b[:,:2],0).prod(1)[None,:]-inter;return np.divide(inter,union,out=np.zeros_like(inter),where=union>0)
def main(scene):
 p=c.verify();inp=next(e for e in p['inputs'] if e['sequence']==scene);assert c.sha(inp['GT'])==inp['GT_sha256'];gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);by={int(f):gt[gt[:,0]==f] for f in np.unique(gt[:,0])};z=np.load(inp['cache']);boxes=z['boxes'];offsets=z['offsets'];episodes=[e for e in json.loads((c.OUT/'GT_events.json').read_text()) if e['sequence']==scene];allq=[];owner_cache={}
 def own(f,k):
  key=(f,k)
  if key not in owner_cache:owner_cache[key]=owner(boxes[offsets[f-1]+k,:4],by.get(f,np.empty((0,9))))
  return owner_cache[key]
 for method in p['methods']:
  name=method['name'];path=c.OUT/'archive'/scene/f'{name}.npz';assert c.sha(path)==json.loads(path.with_suffix('.json').read_text())['sha256'];obs=np.load(path)['observations'];of=collections.defaultdict(list);ot=collections.defaultdict(list)
  for f,t,k in obs:of[int(f)].append((int(t),int(k)));ot[int(t)].append((int(f),int(k)))
  mapping={};matches=[]
  for f in range(1,inp['info']['validation_frames']+1):
   rows=by.get(f,np.empty((0,9)));rows=rows[(rows[:,6]!=0)&(rows[:,7]==1)];oo=of[f]
   if not len(rows) or not oo:continue
   bb=rows[:,2:6].copy();bb[:,2:]+=bb[:,:2];dd=boxes[[int(offsets[f-1])+k for t,k in oo],:4];ov=iou(bb,dd);nr,nc=ov.shape;allowed=ov>=.5;cost=np.zeros((nr,nc+nr));cost[:,:nc]=np.where(allowed,-(min(nr,nc)+1+ov),0.);ii,jj=linear_sum_assignment(cost);pairs=[(int(i),int(j)) for i,j in zip(ii,jj) if j<nc and allowed[i,j]];assert len({i for i,j in pairs})==len(pairs)==len({j for i,j in pairs})
   for i,j in pairs:
    tid,k=oo[j];gid=int(rows[i,1]);mapping[f,gid]=(tid,k,float(ov[i,j]));matches.append([f,gid,tid,k,float(ov[i,j])])
  target=c.OUT/'matches'/scene/f'{name}.npz';target.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(target,matches=np.asarray(matches,float).reshape(-1,5))
  for e in episodes:
   f=e['return_frame'];gid=e['GT'];anchor=mapping.get((e['anchor_frame'],gid));cur=mapping.get((f,gid));q=dict(e,method=name,seed=method.get('seed'),arm=method['arm'],anchor_track=anchor[0] if anchor else None,anchor_det=anchor[1] if anchor else None,return_track=cur[0] if cur else None,return_det=cur[1] if cur else None);rr=by[f];targetgt=rr[(rr[:,1]==gid)&(rr[:,6]!=0)&(rr[:,7]==1)];assert len(targetgt)==1;g=targetgt[0];gb=[g[2],g[3],g[2]+g[4],g[3]+g[5]];d=boxes[offsets[f-1]:offsets[f]];coverage=np.flatnonzero(iou([gb],d[:,:4])[0]>=.5).tolist();clean=[k for k in coverage if own(f,k)==gid];q.update(GT_box=gb,geometric_boxes=coverage,clean_target_boxes=clean,source_last_seen=None,source_missing=None,source_pre_identity_clean=False,anchor_clean=False,same_ID_within5=False)
   if anchor:
    tid=anchor[0];q['anchor_clean']=own(e['anchor_frame'],anchor[1])==gid;hist=ot[tid];times=[v[0] for v in hist];past=hist[:bisect.bisect_left(times,f)];last=past[-1][0];missing=f-last-1;recent=past[-2:];gallery=next(((ff,k) for ff,k in reversed(past) if boxes[offsets[ff-1]+k,4]>=.6),None);q.update(source_last_seen=last,source_missing=missing,source_pre_identity_clean=len(recent)==2 and all(own(ff,k)==gid for ff,k in recent) and gallery is not None and own(*gallery)==gid,source_recent=[dict(frame=ff,det_index=k,owner=own(ff,k)) for ff,k in recent],source_gallery=dict(frame=gallery[0],det_index=gallery[1],owner=own(*gallery)) if gallery else None)
    observed=[ff for ff in range(f,min(inp['info']['validation_frames'],f+5)+1) if (ff,gid) in mapping and mapping[ff,gid][0]==tid];q['same_ID_within5']=bool(observed);q['first_same_ID_return_frame']=observed[0] if observed else None;oldout=next((k for t,k in of[f] if t==tid),None);q['old_source_current_det']=oldout;q['old_source_current_owner']=own(f,oldout) if oldout is not None else None
   if not anchor:category='anchor_unmatched'
   elif not q['anchor_clean']:category='anchor_GT_ownership_ambiguous'
   elif cur and cur[0]==anchor[0]:category='same_ID_return'
   elif q['old_source_current_owner']==gid:category='GT_alignment_duplicate_competition'
   elif not coverage:category='no_cached_detection'
   elif not clean:category='target_detection_ownership_ambiguous'
   elif q['source_missing']>int(inp['info']['fps']):category='source_lifecycle_expired'
   elif not q['source_pre_identity_clean']:category='source_identity_uncertain_or_drifted'
   else:category='needs_stage_diagnosis'
   q.update(category=category,return_status='no_anchor' if not anchor else 'same_ID' if cur and cur[0]==anchor[0] else 'different_ID' if cur else 'unmatched',GT_return_detection_covered=bool(coverage));allq.append(q)
 c.save(c.OUT/'aligned'/f'{scene}.json',allq);print('ALIGNED',scene,len(allq),collections.Counter(q['category'] for q in allq),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--scene',required=True);main(p.parse_args().scene)
