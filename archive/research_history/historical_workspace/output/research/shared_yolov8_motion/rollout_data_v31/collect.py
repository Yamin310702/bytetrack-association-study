"""GT-free policy rollouts; labels/failure decisions only after each frame update."""
import config as s
from tracker import Tracker
from network import load,scorer
from collect_five import owner
import torch,numpy as np,json,hashlib,csv,gzip,collections

def fingerprint(scene,meta,p,q,prior,labels):
 h=hashlib.sha256();h.update(json.dumps([scene,int(meta[0]),int(meta[2]),int(meta[3])]).encode())
 for a in [p,q,prior,labels]:h.update(np.ascontiguousarray(a).tobytes())
 return h.hexdigest()
def main():
 s.freeze();torch.set_num_threads(1);plan=json.loads((s.OUT/'plan.json').read_text());original=json.loads((s.CONTROL/'results/group_inventory.json').read_text());seen=set();extra_inventory=[];stats=[];episodes=set()
 for r in original:
  if r['phase']!='train':continue
  z=np.load(s.OUT/r['path']);a={k:z[k] for k in z.files}
  for i in range(len(a['query'])):
   lo,hi=a['offsets'][i:i+2];seen.add(fingerprint(r['scene'],a['meta'][i],a['pair'][lo:hi],a['query'][i],a['prior'][lo:hi],a['labels'][lo:hi]))
 for scene,info in s.split('train').items():
  z0=np.load(s.cache_path('train',scene));z={k:z0[k] for k in z0.files};fp=s.OUT/'features'/f'train_{scene}.npz';fm=json.loads(fp.with_suffix('.json').read_text());assert s.digest(fp)==fm['feature_sha256'] and s.digest(s.cache_path('train',scene))==fm['cache_sha256'];vec=np.load(fp)['reid'];gtpath=s.DATA/scene/'gt/gt.txt';gt=np.loadtxt(gtpath,delimiter=',',ndmin=2);byf={int(f):gt[gt[:,0]==f] for f in np.unique(gt[:,0])};cached={};groups=[];audits=[]
  def rows(f):return byf.get(info['first_original_frame']+f-1,np.empty((0,9)))
  def own(f,b):
   key=(f,np.asarray(b,float).tobytes())
   if key not in cached:cached[key]=owner(b,rows(f))
   return cached[key]
  for generator in plan['generators']:
   assert s.digest(s.previous.Path(generator['path']))==generator['sha256'];model,_=load(generator['path']);score=scorer(model);snap=[];tracker=Tracker(info['fps'],'Learned',score);plain=Tracker(info['fps'],'Learned',score);counts=collections.Counter();export=[]
   def observe(frame,stage,pool,indices,pf,qf,mask,prior,allowed,gallery):
    for i,t in enumerate(pool):
     if not mask[i].any() or len(t.history)<2:continue
     jj=np.flatnonzero(mask[i]);allj=np.flatnonzero(allowed[i]);when=gallery[t.id][2];hist=list(t.history);gh=next(h for h in reversed(hist) if h[0]==when)
     snap.append(dict(frame=frame,stage=stage,tid=t.id,hist=hist,gallery=gh,jj=jj,all_indices=[int(indices[j]) for j in allj],candidate_indices=[int(indices[j]) for j in jj],p=pf[i,jj].copy(),q=qf[i].copy(),prior=prior[i,jj].copy().astype(np.float32)))
   tracker.observer=observe
   for f in range(1,info['validation_frames']+1):
    snap.clear();lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=vec[lo:hi];past={t.id:list(t.history[-2:]) for t in tracker.tracks};start=len(tracker.events);out=tracker.update(d,v);reference=plain.update(d,v);aa=np.asarray(out,float);bb=np.asarray(reference,float);assert aa.shape==bb.shape and aa.tobytes()==bb.tobytes();export.extend([[ff,tid,x,y,x2-x,y2-y,ss,-1,-1,-1] for ff,tid,x,y,x2,y2,ss in out]);events={(r['stage'],r['track_id']):r['det_index'] for r in tracker.events[start:]};outowners={int(r[1]):own(f,np.array(r[2:6])) for r in out}
    for q in snap:
     hist=q['hist'];anchor=None;pair=None
     for a,b in zip(hist[:-1],hist[1:]):
      oa,ob=own(a[0],a[1]),own(b[0],b[1])
      if oa is not None and oa==ob:anchor=oa;pair=[a,b];break
     if anchor is None:counts['no_identifiable_past_anchor']+=1;continue
     gh=q['gallery']
     if own(gh[0],gh[1])!=anchor:counts['gallery_no_longer_anchor_or_unknown']+=1;continue
     current=rows(f);target=current[(current[:,1]==anchor)&(current[:,6]!=0)&(current[:,7]==1)]
     if len(target)!=1:counts['anchor_not_currently_annotated']+=1;continue
     owners={k:own(f,d[k,:4]) for k in q['all_indices']};labels=np.array([-1 if owners[k] is None else int(owners[k]==anchor) for k in q['candidate_indices']],np.int8);positive=bool((labels==1).any());negative=bool((labels==0).any())
     if not (labels>=0).any():counts['all_candidates_unknown']+=1;continue
     if not positive and (any(g is None for g in owners.values()) or any(g==anchor for g in owners.values())):counts['no_match_not_proven']+=1;continue
     recent=[own(h[0],h[1]) for h in hist[-2:]];contaminated=not all(g==anchor for g in recent);chosen=events.get((q['stage'],q['tid']));chosenowner=own(f,d[chosen,:4]) if chosen is not None else None;covered=False
     if positive and outowners.get(q['tid'])!=anchor:
      for tid,oid in outowners.items():
       ph=past.get(tid,[])
       if tid!=q['tid'] and oid==anchor and len(ph)==2 and all(own(h[0],h[1])==anchor for h in ph):covered=True;break
     if covered:counts['positive_already_covered_by_consistent_other_track']+=1;continue
     kind=[]
     if not positive:kind.append('verified_no_match')
     if positive and negative:kind.append('mixed_person_candidates')
     if chosen is not None and chosenowner not in (None,anchor):kind.append('actual_other_person_selection')
     if positive and outowners.get(q['tid']) is None:kind.append('uncovered_missed_positive')
     if contaminated:kind.append('contaminated_recent_history_with_anchor_gallery')
     if not kind:counts['easy_or_unproven_failure_not_added']+=1;continue
     meta=[f,q['tid'],anchor,{'high':0,'low':1,'recovery':2}[q['stage']],f-hist[-1][0]];key=fingerprint(scene,meta,q['p'],q['q'],q['prior'],labels)
     if key in seen:counts['exact_context_duplicate_not_added']+=1;continue
     seen.add(key);groups.append(dict(p=q['p'],q=q['q'],prior=q['prior'],labels=labels,meta=meta));audits.append(dict(generator=generator['name'],frame=f,source_GT=anchor,stage=q['stage'],source_track=q['tid'],anchor_frames=[h[0] for h in pair],anchor_boxes=[h[1].tolist() for h in pair],history_frames=[h[0] for h in hist[-2:]],history_boxes=[h[1].tolist() for h in hist[-2:]],gallery_frame=gh[0],gallery_box=gh[1].tolist(),candidate_boxes=[d[k,:4].tolist() for k in q['candidate_indices']],all_gate_boxes=[d[k,:4].tolist() for k in q['all_indices']],labels=labels.tolist(),reasons=kind,chosen_index=chosen,chosen_owner=chosenowner));counts['added_unique_queries']+=1
     for k in kind:counts['reason_'+k]+=1
     episodes.add((scene,generator['name'],q['tid'],anchor,q['stage'],(f-1)//30))
    if f%100==0:print('COLLECT',scene,generator['name'],f,dict(counts),flush=True)
   ep=s.OUT/'training_replays'/f'{scene}_{generator["name"]}.txt';ep.parent.mkdir(parents=True,exist_ok=True)
   with ep.open('w',newline='') as h:csv.writer(h).writerows(export)
   stats.append(dict(scene=scene,generator=generator['name'],frames=info['validation_frames'],output_sha256=s.digest(ep),observed_and_plain_outputs_byte_exact=True,counts=dict(counts)));s.save(s.OUT/'collection_stats.json',stats)
  if groups:
   path=s.OUT/'extra_groups'/f'train_{scene}.npz';path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,pair=np.concatenate([g['p'] for g in groups]),query=np.stack([g['q'] for g in groups]),prior=np.concatenate([g['prior'] for g in groups]),labels=np.concatenate([g['labels'] for g in groups]),offsets=np.r_[0,np.cumsum([len(g['labels']) for g in groups])],meta=np.array([g['meta'] for g in groups],np.int64))
   with gzip.open(path.with_suffix('.audit.json.gz'),'wt') as h:json.dump(audits,h)
   row=dict(phase='train',scene=scene,groups=len(groups),positive_queries=sum(bool((g['labels']==1).any()) for g in groups),no_match_queries=sum(not bool((g['labels']==1).any()) for g in groups),mixed_identity_queries=sum(bool((g['labels']==1).any() and (g['labels']==0).any()) for g in groups),path=str(path.relative_to(s.OUT)),sha256=s.digest(path),GT_sha256=s.digest(gtpath),source='new training-only rollout contexts,not new images');extra_inventory.append(row);print('EXTRA SCENE COMPLETE',row,flush=True)
 s.save(s.OUT/'extra_inventory.json',extra_inventory);s.save(s.OUT/'group_inventory.json',original+extra_inventory);s.save(s.OUT/'collection_checks.json',dict(train_scenes_only=True,all_observed_vs_plain_rollouts_exact=True,new_images=0,new_people_claim=False,unique_extra_queries=sum(r['groups'] for r in extra_inventory),coarse_track_stage_30frame_blocks=len(episodes),coarse_blocks_not_independent_people_or_adjudicated_episodes=True,base_inventory_sha256=s.digest(s.CONTROL/'results/group_inventory.json')));print('TRAINING ROLLOUT COLLECTION COMPLETE',sum(r['groups'] for r in extra_inventory),flush=True)
if __name__=='__main__':main()
