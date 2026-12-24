"""Non-mutating observer collects actual neural mistakes after GT-free decisions."""
import common as c
import json,argparse,gzip,collections,hashlib

def main(scene):
 p=c.verify();c.setup();import numpy as np,torch
 from gap_tracker import Tracker
 from network import load,scorer
 from labels import owner
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);inp=next(e for e in p['inputs'] if e['sequence']==scene);assert c.sha(inp['cache'])==inp['cache_sha256'] and c.sha(inp['GT'])==inp['GT_sha256'];loaded=np.load(inp['cache']);z={k:loaded[k] for k in loaded.files};loaded.close();gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);by={int(f):gt[gt[:,0]==f] for f in np.unique(gt[:,0])};memo={};seen=set();groups=[];audit=[];review=[];stats=[]
 def own(f,b):
  key=(f,np.asarray(b,float).tobytes())
  if key not in memo:memo[key]=owner(b,by.get(f,np.empty((0,9))))
  return memo[key]
 for m in p['methods']:
  name=m['name'];score=scorer(load(m['path'])[0]);t=Tracker(inp['info']['fps'],'Learned',score,max_low_gap=4);snap=[];counts=collections.Counter();obs=[]
  def observe(f,stage,pool,indices,pf,qf,mask,prior,allowed,gallery):
   if stage=='confirmation':return
   dp,dq=score(pf,qf);reward=prior.copy();reward[mask]+=(dp-dq[:,None])[mask]
   for i,a in enumerate(pool):
    counts['source_stage_queries']+=1;jj=np.flatnonzero(mask[i])
    if not len(jj) or len(a.history)<2 or a.id not in gallery:continue
    when=gallery[a.id][2];gh=next(h for h in reversed(a.history) if h[0]==when);snap.append(dict(stage=stage,frame=f,tid=a.id,hist=list(a.history),gallery=gh,indices=[int(indices[j]) for j in jj],all_gate_indices=[int(indices[j]) for j in np.flatnonzero(allowed[i])],p=pf[i,jj].copy(),q=qf[i].copy(),prior=prior[i,jj].astype(np.float32).copy(),reward=reward[i,jj].copy(),missing=f-a.last_seen-1))
  t.observer=observe
  for f in range(1,inp['info']['validation_frames']+1):
   snap.clear();lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];before=len(t.events);out=t.update(d,z['reid'][lo:hi]);ev=t.events[before:];actual={a['track_id']:a for a in ev if a['stage']!='birth'};index={a['track_id']:a['det_index'] for a in ev}
   obs.extend([f,int(a[1]),int(index[a[1]])] for a in out)
   for s in snap:
    selected=actual.get(s['tid']);selected_owner=own(f,d[selected['det_index'],:4]) if selected else None;hist=s['hist'];anchor=None;pair=None
    for a,b in zip(hist[:-1],hist[1:]):
     if b[0]!=a[0]+1:continue
     ga,gb=own(a[0],a[1]),own(b[0],b[1])
     if ga is not None and ga==gb:anchor=ga;pair=[a,b];break
    if anchor is None:counts['uncertain_first_anchor']+=1;continue
    if any(own(h[0],h[1])!=anchor for h in hist[-2:]) or own(s['gallery'][0],s['gallery'][1])!=anchor:counts['uncertain_recent_or_gallery']+=1;continue
    rr=by.get(f,np.empty((0,9)));tar=rr[(rr[:,1]==anchor)&(rr[:,6]!=0)&(rr[:,7]==1)]
    if len(tar)!=1:counts['source_not_currently_annotated']+=1;continue
    if selected_owner==anchor:counts['source_correctly_updated']+=1;continue
    # If source updated in a different stage, this snapshot cannot train that choice.
    if selected and selected['stage']!=s['stage']:counts['choice_outside_this_stage']+=1;continue
    inds=s['indices'];owners=[own(f,d[k,:4]) for k in inds];labels=np.array([-1 if a is None else int(a==anchor) for a in owners],np.int8);haspos=bool((labels==1).any());hasneg=bool((labels==0).any());local=inds.index(selected['det_index']) if selected and selected['det_index'] in inds else None;kind=None;exclude=None
    if selected:
     if local is None:exclude='selected_edge_has_no_model_features'
     elif selected_owner is None:exclude='selected_identity_unknown'
     elif haspos and hasneg:kind='wrong_choice_rival'
     else:
      allowners=[own(f,d[k,:4]) for k in s['all_gate_indices']]
      if all(g is not None and g!=anchor for g in allowners) and all(g is not None for g in owners):kind='false_accept_no_match'
      else:exclude='no_match_label_not_proven'
    elif haspos:
     if all(g is not None for g in owners):kind='missed_positive'
     else:exclude='missed_positive_has_unknown_candidates'
    else:counts['no_verified_positive_or_actual_wrong_choice']+=1;continue
    rec=dict(sequence=scene,method=name,seed=m['seed'],frame=f,source_track=s['tid'],source_GT=anchor,stage=s['stage'],missing=s['missing'],anchor_frames=[h[0] for h in pair],anchor_boxes=[h[1].tolist() for h in pair],recent_frames=[h[0] for h in hist[-2:]],recent_boxes=[h[1].tolist() for h in hist[-2:]],gallery_frame=s['gallery'][0],gallery_box=s['gallery'][1].tolist(),candidate_indices=inds,candidate_boxes=[d[k,:4].tolist() for k in inds],candidate_scores=[float(d[k,4]) for k in inds],owners=owners,labels=labels.tolist(),all_gate_indices=s['all_gate_indices'],all_gate_boxes=[d[k,:4].tolist() for k in s['all_gate_indices']],rewards=s['reward'].tolist(),selected_index=selected['det_index'] if selected else None,selected_local=local,selected_owner=selected_owner,current_source_GT_box=[float(tar[0,2]),float(tar[0,3]),float(tar[0,2]+tar[0,4]),float(tar[0,3]+tar[0,5])],human_review='pending')
    if exclude:
     counts[exclude]+=1
     if haspos or selected_owner is not None:review.append(dict(rec,exclude=exclude))
     continue
    counts[kind+'_before_dedup']+=1;key=hashlib.sha256(json.dumps([scene,f,anchor,s['stage']]).encode()+b''.join(np.ascontiguousarray(a).tobytes() for a in [s['p'],s['q'],s['prior'],labels])).hexdigest()
    if key in seen:counts['duplicate_context']+=1;continue
    seen.add(key);rec.update(query_id=key[:20],kind=kind,event_id=f'{scene}:{f}:{anchor}:{s["stage"]}');groups.append(dict(p=s['p'],q=s['q'],prior=s['prior'],labels=labels,meta=[f,s['tid'],anchor,{'high':0,'low':1,'recovery':2}[s['stage']],s['missing'],4]));audit.append(rec);counts[kind+'_kept']+=1
   if f%200==0:print(scene,name,f,'strict hard contexts',len(groups),flush=True)
  ref=np.load(c.Path(p['archive_reference'])/scene/f'{name}.npz')['observations'];a=np.asarray(obs,np.int64).reshape(-1,3);assert a.shape==ref.shape and a.tobytes()==ref.tobytes(),'Mining observer changed decisions';stats.append(dict(method=name,frames=inp['info']['validation_frames'],archive_ID_and_detection_index_byte_exact=True,counts=dict(counts)))
 path=c.OUT/'groups'/f'{scene}.npz';path.parent.mkdir(exist_ok=True)
 if groups:np.savez_compressed(path,pair=np.concatenate([g['p'] for g in groups]),query=np.stack([g['q'] for g in groups]),prior=np.concatenate([g['prior'] for g in groups]),labels=np.concatenate([g['labels'] for g in groups]),offsets=np.r_[0,np.cumsum([len(g['labels']) for g in groups])],meta=np.asarray([g['meta'] for g in groups],np.int64))
 else:np.savez_compressed(path,pair=np.empty((0,18),np.float32),query=np.empty((0,9),np.float32),prior=np.empty(0,np.float32),labels=np.empty(0,np.int8),offsets=np.array([0]),meta=np.empty((0,6),np.int64))
 with gzip.open(path.with_suffix('.audit.json.gz'),'wt') as h:json.dump(audit,h)
 # Deterministic review sample, cap by stage/reason; never enter strict group arrays.
 buckets=collections.Counter();kept=[];dedup=set()
 for r in review:
  key=(r['stage'],r['exclude']);identity=(r['frame'],r['source_GT'],r['stage'],r['exclude'])
  if identity in dedup or buckets[key]>=40:continue
  dedup.add(identity);buckets[key]+=1;kept.append(r)
 with gzip.open(path.with_suffix('.review.json.gz'),'wt') as h:json.dump(kept,h)
 c.save(path.with_suffix('.json'),dict(scene=scene,path=str(path.relative_to(c.OUT)),sha256=c.sha(path),contexts=len(groups),unique_events=len({r['event_id'] for r in audit}),source_ids=len({r['source_GT'] for r in audit}),classes=dict(collections.Counter(r['kind'] for r in audit)),review_sample=len(kept),stats=stats));print('MINING COMPLETE',scene,len(groups),flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--scene',required=True);main(a.parse_args().scene)
