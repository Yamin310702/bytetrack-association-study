"""Observe unchanged natural tracker; label after decisions using training GT only."""
import common as c
import argparse,json,gzip,collections,hashlib

def main(scene):
 plan=c.verify();c.setup();import torch,numpy as np
 from gap_tracker import Tracker
 from network import load,scorer
 from labels import owner
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 inp=next(e for e in json.loads((c.OUT/'ready_inputs.json').read_text()) if e['sequence']==scene);info=inp['info']
 for key in ['cache','features','GT']:assert c.sha(inp[key])==inp[key+'_sha256']
 z=np.load(inp['cache']);v=np.load(inp['features'])['reid'];gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);gtf={int(f):gt[gt[:,0]==f] for f in np.unique(gt[:,0])};memo={};seen=set();groups=[];audit=[];reviews=[];stats=[]
 def rows(f):
  assert 1<=f<=info['validation_frames'];return gtf.get(info['first_original_frame']+f-1,np.empty((0,9)))
 def own(f,b):
  key=(f,np.asarray(b,float).tobytes())
  if key not in memo:memo[key]=owner(b,rows(f))
  return memo[key]
 for generator in plan['generators']:
  score=None
  if generator!='IoU':
   seed=int(generator.split('_s')[1]);score=scorer(load(next(e['path'] for e in plan['models'] if e['seed']==seed))[0])
  arm='IoU' if generator=='IoU' else 'Learned';track=Tracker(info['fps'],arm,score,max_low_gap=4);plain=Tracker(info['fps'],arm,score,max_low_gap=4);snap=[];counts=collections.Counter()
  def observe(frame,stage,pool,indices,pf,qf,mask,prior,allowed,gallery):
   if frame<inp['collection_start_original'] or stage not in plan['stages']:return
   counts[stage+'_source_queries']+=len(pool)
   for i,t in enumerate(pool):
    jj=np.flatnonzero(mask[i])
    if len(jj)<2:continue
    counts[stage+'_at_least2_feature_candidates']+=1
    if len(t.history)<2 or t.id not in gallery:counts['insufficient_source_history']+=1;continue
    when=gallery[t.id][2];gh=next(h for h in reversed(t.history) if h[0]==when)
    snap.append(dict(stage=stage,frame=frame,tid=t.id,history=list(t.history),gallery=gh,p=pf[i,jj].copy(),q=qf[i].copy(),prior=prior[i,jj].astype(np.float32).copy(),indices=[int(indices[j]) for j in jj],missing=frame-t.last_seen-1))
  track.observer=observe
  for f in range(1,info['validation_frames']+1):
   snap.clear();lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];out=track.update(d,v[lo:hi]);ref=plain.update(d,v[lo:hi]);a=np.asarray(out,float);b=np.asarray(ref,float);assert a.shape==b.shape and a.tobytes()==b.tobytes()
   actual={(e['stage'],e['track_id']):e['det_index'] for e in track.events if e['frame']==f}
   for q in snap:
    hist=q['history'];assert all(h[0]<f for h in hist);anchor=None;anchor_pair=None
    for a,b in zip(hist[:-1],hist[1:]):
     if b[0]!=a[0]+1:continue
     ga,gb=own(a[0],a[1]),own(b[0],b[1])
     if ga is not None and ga==gb:anchor=ga;anchor_pair=[a,b];break
    reason=None
    if anchor is None:reason='no_clean_consecutive_anchor'
    elif any(own(h[0],h[1])!=anchor for h in hist[-2:]):reason='recent_history_uncertain_or_different'
    elif own(q['gallery'][0],q['gallery'][1])!=anchor:reason='gallery_uncertain_or_different'
    else:
     rr=rows(f);tar=rr[(rr[:,1]==anchor)&(rr[:,6]!=0)&(rr[:,7]==1)]
     if len(tar)!=1:reason='anchor_not_currently_annotated'
    owners=[own(f,d[k,:4]) for k in q['indices']];labels=np.array([-1 if g is None or reason else int(g==anchor) for g in owners],np.int8);haspos=bool((labels==1).any());hasneg=bool((labels==0).any());selected=actual.get((q['stage'],q['tid']));selectedlocal=q['indices'].index(selected) if selected in q['indices'] else None
    rec=dict(sequence=scene,generator=generator,frame=f,original_frame=info['first_original_frame']+f-1,stage=q['stage'],missing=q['missing'],source_track=q['tid'],source_GT=anchor,anchor_frames=[h[0] for h in anchor_pair] if anchor_pair else [],anchor_boxes=[h[1].tolist() for h in anchor_pair] if anchor_pair else [],recent_frames=[h[0] for h in hist[-2:]],recent_boxes=[h[1].tolist() for h in hist[-2:]],gallery_frame=q['gallery'][0],gallery_box=q['gallery'][1].tolist(),candidate_indices=q['indices'],candidate_boxes=[d[k,:4].tolist() for k in q['indices']],candidate_scores=[float(d[k,4]) for k in q['indices']],candidate_owners=owners,candidate_IoUs=[float(x) for x in q['p'][:,2]],candidate_cosines=[float(x) for x in q['p'][:,0]],labels=labels.tolist(),selected_candidate_local=selectedlocal,actual_selected_label=int(labels[selectedlocal]) if selectedlocal is not None else None,source_failure=reason,human_review='pending',augmentation=False)
    if reason:
     counts[reason]+=1
     # Representative uncertain identity candidates: explicitly excluded from NPZ.
     if len({g for g in owners if g is not None})>=2:reviews.append(dict(rec,review_reason=reason))
     continue
    if not (haspos and hasneg):
     counts[q['stage']+'_no_positive_and_negative']+=1
     if any(g is None for g in owners):reviews.append(dict(rec,review_reason='candidate_identity_unknown'))
     continue
    key=hashlib.sha256(json.dumps([scene,f,anchor,q['stage']]).encode()+b''.join(np.ascontiguousarray(x).tobytes() for x in [q['p'],q['q'],q['prior'],labels])).hexdigest();counts[q['stage']+'_clean_rival_before_dedup']+=1
    if key in seen:counts['duplicate_context']+=1;continue
    seen.add(key);rec['query_id']=key[:20];rec['event_id']=f'{scene}:{f}:{anchor}:{q["stage"]}';rec['auto_label_status']='strict_spatial_proxy';groups.append(dict(p=q['p'],q=q['q'],prior=q['prior'],labels=labels,meta=[f,q['tid'],anchor,{'high':0,'low':1,'recovery':2}[q['stage']],q['missing'],4]));audit.append(rec);counts[q['stage']+'_kept']+=1
   if f%150==0:print(scene,generator,f,'rival contexts',len(groups),flush=True)
  stats.append(dict(generator=generator,frames=info['validation_frames'],observer_plain_numeric_byte_exact=True,counts=dict(counts)))
 p=c.OUT/'groups'/f'train_{scene}.npz';p.parent.mkdir(parents=True,exist_ok=True)
 if groups:np.savez_compressed(p,pair=np.concatenate([r['p'] for r in groups]),query=np.stack([r['q'] for r in groups]),prior=np.concatenate([r['prior'] for r in groups]),labels=np.concatenate([r['labels'] for r in groups]),offsets=np.r_[0,np.cumsum([len(r['labels']) for r in groups])],meta=np.array([r['meta'] for r in groups],np.int64))
 else:np.savez_compressed(p,pair=np.empty((0,18),np.float32),query=np.empty((0,9),np.float32),prior=np.empty(0,np.float32),labels=np.empty(0,np.int8),offsets=np.array([0]),meta=np.empty((0,6),np.int64))
 with gzip.open(p.with_suffix('.audit.json.gz'),'wt') as h:json.dump(audit,h)
 # Limit review exports by stage/reason after observing all frames, not by label quality.
 review_seen=set();kept=[];bucket=collections.Counter()
 for r in reviews:
  key=(r['frame'],r['source_track'],r['stage'],r['review_reason']);b=(r['stage'],r['review_reason'])
  if key in review_seen or bucket[b]>=25:continue
  review_seen.add(key);bucket[b]+=1;kept.append(r)
 with gzip.open(p.with_suffix('.review.json.gz'),'wt') as h:json.dump(kept,h)
 row=dict(phase='train',collection_start_original=inp['collection_start_original'],collection_frames=info['validation_frames']-inp['collection_start_original']+1,scene=scene,path=str(p.relative_to(c.OUT)),sha256=c.sha(p),groups=len(groups),unique_events=len({r['event_id'] for r in audit}),source_identities=len({r['source_GT'] for r in audit}),stages=dict(collections.Counter(r['stage'] for r in audit)),long_gap_missing2to4=sum(2<=r['missing']<=4 for r in audit),recovery_gap1=sum(r['stage']=='recovery' and r['missing']==1 for r in audit),uncertain_review_examples=len(kept),raw_uncertain_review_count=len(reviews),stats=stats);c.save(p.with_suffix('.json'),row);print('COMPLETE',json.dumps(row),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--scene',required=True);main(p.parse_args().scene)
