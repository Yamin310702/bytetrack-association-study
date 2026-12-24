import common as c
import numpy as np,torch,json,collections,hashlib,time
from relink_tracker import Tracker
from features import make
from assignment import iou_matrix
from matching_geometry import hold_observed_size
from network import load,scorer
from mining import anchor,targets,mining_mask
def fingerprint(scene,frame,gt,p,q,y):
 h=hashlib.sha256(json.dumps([scene,int(frame),int(gt)]).encode())
 for x in [p,q,y.astype(np.int8)]:h.update(np.ascontiguousarray(x).tobytes())
 return h.hexdigest()
def main():
 p=c.prepare();c.lock_code('collection',['collect.py','mining.py','test_mining.py']);torch.set_num_threads(1);owner=c.module('v65_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;seen={k:set() for k in ['strict','hard_extra','selection']};blocks={k:set() for k in seen};groups={};records=[];checks=[];statistics={}
 for e in p['base_data']:
  with np.load(e['path']) as archive:
   z={name:archive[name] for name in archive.files}
   for i,meta in enumerate(z['meta']):
    a,b=z['offsets'][i:i+2];fp=fingerprint(e['scene'],meta[0],meta[2],z['pair'][a:b],z['query'][i],z['labels'][a:b]);seen['strict'].add(fp);seen['hard_extra'].add(fp)
 for e in p['full_inputs']:
  scene=e['sequence'];frames=e['info']['validation_frames'];bound=p['train_boundaries'][scene];gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,frames+1)};present={f:set(rows[(rows[:,6]!=0)&(rows[:,7]==1),1].astype(int)) for f,rows in gg.items()}
  for seed in p['seeds']:
   cp=c.OUT/'cache'/f's{seed}'/f'{scene}.npz'
   while not cp.with_suffix('.json').exists():
    print('WAIT CACHE',scene,seed,flush=True);time.sleep(30)
   meta=json.loads(cp.with_suffix('.json').read_text());assert c.sha(cp)==meta['cache_sha256'];assert meta['model_sha256']==next(m['sha256'] for m in p['detectors'] if m['seed']==seed)
   with np.load(cp) as zz:z={k:zz[k] for k in zz.files}
   owners={};lookup={}
   for f in range(1,frames+1):
    a,b=z['offsets'][f-1:f+1];owners[f]=[owner(box[:4],gg[f]) for box in z['boxes'][a:b]];lookup[f]={np.asarray(box[:4],np.float64).tobytes():o for box,o in zip(z['boxes'][a:b],owners[f])}
   def own(f,b):return lookup[int(f)].get(np.asarray(b,np.float64).tobytes())
   model,_=load(next(m['path'] for m in p['rank_models'] if m['seed']==seed));before={k:v.clone() for k,v in model.state_dict().items()};fn=scorer(model);snaps=[];stats=collections.Counter()
   def observe(frame,stage,pool,indices,pf,qf,mask,prior,allowed,gallery):
    if stage!='relink':return
    predictions={t.id:hold_observed_size(t.filter.box(),t.box) if t.state=='lost' else t.filter.box() for t in pool};ov=iou_matrix([predictions[t.id] for t in pool],dd[indices,:4]);rp,rq,_,rm=make(pool,indices,dd,vv,predictions,gallery,frame,e['info']['fps'],ov,allowed);assert np.array_equal(rp,pf) and np.array_equal(rq,qf) and np.array_equal(rm,mask)
    variants=[('deployment',pf,qf,mask)]
    if frame<=bound:
     ev=[x for x in t.events if x['frame']==frame and x['stage']!='birth'];output=[[frame,x['track_id'],*dd[x['det_index'],:4],dd[x['det_index'],4]] for x in ev];broad=mining_mask(pool,indices,dd,vv,gallery,output);assert (~allowed|broad).all();bp,bq,_,bm=make(pool,indices,dd,vv,predictions,gallery,frame,e['info']['fps'],ov,broad);variants.append(('offline_broad',bp,bq,bm))
    for mode,pair,query,valid in variants:
     for i,source in enumerate(pool):
      jj=np.flatnonzero(valid[i])
      if not len(jj):continue
      when=gallery[source.id][2];gh=next((h for h in source.history if h[0]==when),None);snaps.append(dict(mode=mode,track=source.id,gap=frame-source.last_seen-1,history=[(ff,bb.copy(),ss) for ff,bb,ss in source.history],gallery_frame=when,gallery_box=gh[1].copy() if gh is not None else None,indices=[indices[j] for j in jj],pair=pair[i,jj].copy(),query=query[i].copy()))
   t=Tracker(e['info']['fps'],'Learned',fn,observer=observe,max_low_gap=4,relink_enabled=True);plain=Tracker(e['info']['fps'],'Learned',fn,max_low_gap=4,relink_enabled=True)
   for f in range(1,frames+1):
    snaps.clear();a,b=z['offsets'][f-1:f+1];dd=np.asarray(z['boxes'][a:b],dtype=float);vv=z['reid'][a:b];start=len(t.events);out=np.asarray(t.update(dd,vv),float);ref=np.asarray(plain.update(dd,vv),float);assert out.shape==ref.shape and out.tobytes()==ref.tobytes();chosen={ev['track_id']:ev['det_index'] for ev in t.events[start:] if ev['stage']=='relink'}
    for ss in snaps:
     stats['snapshots_'+ss['mode']]+=1;aid=anchor(ss,own);co=[owners[f][k] for k in ss['indices']];selected=chosen.get(ss['track']);selected_owner=owners[f][selected] if selected is not None else None
     variants=[]
     if f<=bound:
      if ss['mode']=='deployment' and aid['strict'] is not None:variants.append(('strict',aid['strict'],'strict_recent'))
      identity=aid['strict'] if aid['strict'] is not None else aid['historical']
      if identity is not None:variants.append(('hard_extra',identity,'strict_recent' if aid['strict'] is not None else 'historical_high'))
     elif ss['mode']=='deployment':
      identity=aid['strict'] if aid['strict'] is not None else aid['historical']
      if identity is not None:variants.append(('selection',identity,'strict_recent' if aid['strict'] is not None else 'historical_high'))
     if not variants:stats['source_unproven_excluded']+=1;continue
     for kind,identity,anchor_kind in variants:
      y=targets(identity,co,present[f])
      if y is None:stats['target_unproven_excluded']+=1;continue
      positive=bool((y==1).any());mixed=positive and bool((y==0).any());negative=bool((y==0).any());labelkind='mixed' if mixed else 'positive' if positive else 'no_match';fp=fingerprint(scene,f,identity,ss['pair'],ss['query'],y);block=(scene,identity,labelkind,(f-1)//(30 if kind=='strict' else 10))
      if fp in seen[kind]:stats['duplicate_'+kind]+=1;continue
      if kind!='selection' and block in blocks[kind]:stats['cap_'+kind]+=1;continue
      seen[kind].add(fp);blocks[kind].add(block);record=dict(dataset=kind,phase='selection' if kind=='selection' else 'train',scene=scene,seed=seed,frame=f,source_track=ss['track'],anchor_GT=identity,anchor_kind=anchor_kind,anchor_details=aid,source_gallery_frame=ss['gallery_frame'],source_last_frame=ss['history'][-1][0],gap=ss['gap'],candidate_mode=ss['mode'],candidate_indices=ss['indices'],candidate_owners=co,labels=y.tolist(),label_kind=labelkind,negative_pairs=int((y==0).sum()),selected_det=selected,selected_owner=selected_owner,known_wrong_selected=selected_owner is not None and selected_owner!=identity,fingerprint=fp,detector_sha256=meta['model_sha256']);records.append(record);groups.setdefault((kind,scene),[]).append((ss['pair'],ss['query'],y,[f,ss['track'],identity,3,ss['gap']+1],record));stats['added_'+kind+'_'+labelkind]+=1
    if f%250==0:print('MINE',scene,seed,f,'/',frames,dict(stats),flush=True)
   assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items());checks.append(dict(scene=scene,seed=seed,frames=frames,observer_plain_exact=True,model_unchanged=True,cache_sha256=meta['cache_sha256']));statistics[f'{scene}_s{seed}']=dict(stats);print('ROLLOUT COMPLETE',scene,seed,dict(stats),flush=True)
 strict_fps={r['fingerprint'] for r in records if r['dataset']=='strict'};inventory=[];retained=[]
 for (kind,scene),rr in sorted(groups.items()):
  if kind=='hard_extra':rr=[r for r in rr if r[4]['fingerprint'] not in strict_fps]
  if not rr:continue
  path=c.OUT/'groups'/f'{kind}_{scene}.npz';path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,pair=np.concatenate([x[0] for x in rr]),query=np.stack([x[1] for x in rr]),labels=np.concatenate([x[2] for x in rr]),offsets=np.r_[0,np.cumsum([len(x[2]) for x in rr])],meta=np.array([x[3] for x in rr]));retained.extend(x[4] for x in rr);inventory.append(dict(dataset=kind,phase='selection' if kind=='selection' else 'train',scene=scene,path=str(path),sha256=c.sha(path),queries=len(rr),positive=sum((x[2]==1).any() for x in rr).item(),no_match=sum(not(x[2]==1).any() for x in rr),mixed=sum(bool((x[2]==1).any() and (x[2]==0).any()) for x in rr),negative_pairs=sum(int((x[2]==0).sum()) for x in rr),candidate_modes=dict(collections.Counter(x[4]['candidate_mode'] for x in rr)),anchor_kinds=dict(collections.Counter(x[4]['anchor_kind'] for x in rr))))
 assert any(r['dataset']=='strict' for r in inventory) and any(r['dataset']=='selection' for r in inventory)
 c.save(c.OUT/'inventory.json',inventory);c.save(c.OUT/'query_audit.json',retained);c.save(c.OUT/'collection_checks.json',checks);c.save(c.OUT/'collection_stats.json',statistics);print('COLLECTION COMPLETE',json.dumps(inventory,indent=2),flush=True)
if __name__=='__main__':main()
