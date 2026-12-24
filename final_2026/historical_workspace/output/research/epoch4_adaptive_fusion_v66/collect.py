import common as c
import torch,numpy as np,json,collections,hashlib
from network import load,scorer
from tracker import Tracker
from mining import anchor,targets
def fingerprint(scene,frame,gt,p,q,y):
 h=hashlib.sha256(json.dumps([scene,int(frame),int(gt)]).encode())
 for a in [p,q,y.astype(np.int8)]:h.update(np.ascontiguousarray(a).tobytes())
 return h.hexdigest()
def main():
 p=c.prepare();c.lock_code('collection',['collect.py']);torch.set_num_threads(1);owner=c.module('v66_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;seen={'train':set(),'selection':set()};blocks=set();groups={};labels=[];checks=[];statsall={}
 for e in p['base_data']:
  with np.load(e['path']) as zz:z={k:zz[k] for k in zz.files}
  for i,meta in enumerate(z['meta']):
   a,b=z['offsets'][i:i+2];seen['train'].add(fingerprint(e['scene'],meta[0],meta[2],z['pair'][a:b],z['query'][i],z['labels'][a:b]))
 for e in p['full_inputs']:
  scene=e['sequence'];frames=e['info']['validation_frames'];boundary=p['train_boundaries'][scene];gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,frames+1)};present={f:set(rows[(rows[:,6]!=0)&(rows[:,7]==1),1].astype(int)) for f,rows in gg.items()}
  for seed in p['seeds']:
   entry=next(r for r in p['cached_E4'] if r['sequence']==scene and r['seed']==seed)
   with np.load(entry['path']) as zz:z={k:zz[k] for k in zz.files}
   owners={};lookup={}
   for f in range(1,frames+1):
    a,b=z['offsets'][f-1:f+1];owners[f]=[owner(x[:4],gg[f]) for x in z['boxes'][a:b]];lookup[f]={np.asarray(box[:4],np.float64).tobytes():oid for box,oid in zip(z['boxes'][a:b],owners[f])}
   def own(frame,box):return lookup[int(frame)].get(np.asarray(box,np.float64).tobytes())
   m,_=load(next(r['path'] for r in p['rank_models'] if r['seed']==seed));before={k:v.clone() for k,v in m.state_dict().items()};predict=scorer(m);snaps=[];stats=collections.Counter()
   def observe(frame,stage,pool,indices,pf,qf,mask,prior,allowed,gallery):
    if stage not in ['high','low','recovery']:return
    for i,t in enumerate(pool):
     if len(t.history)<2 or t.id not in gallery or not mask[i].any():continue
     jj=np.flatnonzero(mask[i]);allj=np.flatnonzero(allowed[i]);when=gallery[t.id][2];gh=next((x for x in t.history if x[0]==when),None);snaps.append(dict(frame=frame,stage=stage,track=t.id,gap=frame-t.last_seen-1,history=[(ff,b.copy(),s) for ff,b,s in t.history],gallery_frame=when,gallery_box=gh[1].copy() if gh else None,indices=[indices[j] for j in jj],all_indices=[indices[j] for j in allj],pair=pf[i,jj].copy(),query=qf[i].copy()))
   t=Tracker(e['info']['fps'],'Learned',predict,observer=observe,max_low_gap=15,gate_mode='selective');plain=Tracker(e['info']['fps'],'Learned',predict,max_low_gap=15,gate_mode='selective')
   for f in range(1,frames+1):
    snaps.clear();a,b=z['offsets'][f-1:f+1];d=np.asarray(z['boxes'][a:b],float);v=z['reid'][a:b];start=len(t.events);out=np.asarray(t.update(d,v));ref=np.asarray(plain.update(d,v));assert out.shape==ref.shape and out.tobytes()==ref.tobytes();phase='train' if f<=boundary else 'selection';selected={(x['stage'],x['track_id']):x['det_index'] for x in t.events[start:] if x['stage']!='birth'}
    for ss in snaps:
     stats['queries_seen']+=1;identity=anchor(ss,own);gtid=identity['strict'] if identity['strict'] is not None else identity['historical']
     if gtid is None:stats['unknown_source_excluded']+=1;continue
     oo=[owners[f][k] for k in ss['indices']];alloo=[owners[f][k] for k in ss['all_indices']];y=targets(gtid,oo,present[f])
     if y is None or (not(y==1).any() and (None in alloo or gtid in alloo)):stats['unknown_target_excluded']+=1;continue
     positive=bool((y==1).any());mixed=positive and bool((y==0).any());kind='mixed' if mixed else 'positive' if positive else 'no_match';fp=fingerprint(scene,f,gtid,ss['pair'],ss['query'],y);block=(scene,gtid,ss['stage'],kind,(f-1)//10)
     if fp in seen[phase]:stats['exact_duplicate']+=1;continue
     if phase=='train' and block in blocks:stats['temporal_cap']+=1;continue
     seen[phase].add(fp);blocks.add(block);record=dict(phase=phase,scene=scene,seed=seed,frame=f,track_id=ss['track'],anchor_GT=gtid,anchor_kind='strict' if identity['strict'] is not None else 'historical_high',anchor_details=identity,gallery_frame=ss['gallery_frame'],last_observation_frame=ss['history'][-1][0],stage=ss['stage'],gap=ss['gap'],candidate_owners=oo,all_allowed_owners=alloo,labels=y.tolist(),kind=kind,fingerprint=fp);labels.append(record);groups.setdefault((phase,scene),[]).append((ss['pair'],ss['query'],y,[f,ss['track'],gtid,{'high':0,'low':1,'recovery':2}[ss['stage']],ss['gap']+1],record));stats[phase+'_'+kind]+=1
    if f%250==0:print('COLLECT',scene,seed,f,dict(stats),flush=True)
   assert all(torch.equal(v,before[k]) for k,v in m.state_dict().items());checks.append(dict(seed=seed,scene=scene,frames=frames,observer_plain_exact=True,weights_unchanged=True));statsall[f'{scene}_s{seed}']=dict(stats)
 # Append all nonduplicate V65 training contexts; never selection rows.
 for e in p['hard_data']:
  with np.load(e['path']) as zz:z={k:zz[k] for k in zz.files}
  for i,meta in enumerate(z['meta']):
   a,b=z['offsets'][i:i+2];pp,qq,y=z['pair'][a:b],z['query'][i],z['labels'][a:b];fp=fingerprint(e['scene'],meta[0],meta[2],pp,qq,y)
   if fp in seen['train']:continue
   seen['train'].add(fp);record=dict(phase='train',scene=e['scene'],frame=int(meta[0]),anchor_GT=int(meta[2]),stage='V65_augmentation',kind='mixed' if (y==1).any() and (y==0).any() else 'positive' if (y==1).any() else 'no_match',labels=y.tolist(),fingerprint=fp,source_group=e['path'],source_group_sha256=e['sha256'],source_index=i);labels.append(record);groups.setdefault(('augmentation',e['scene']),[]).append((pp,qq,y,meta,record))
 inventory=[]
 for (phase,scene),rr in sorted(groups.items()):
  path=c.OUT/'groups'/f'{phase}_{scene}.npz';path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,pair=np.concatenate([r[0] for r in rr]),query=np.stack([r[1] for r in rr]),labels=np.concatenate([r[2] for r in rr]),offsets=np.r_[0,np.cumsum([len(r[2]) for r in rr])],meta=np.stack([r[3] for r in rr]));inventory.append(dict(phase='train' if phase=='augmentation' else phase,kind=phase,scene=scene,path=str(path),sha256=c.sha(path),queries=len(rr),positive=sum(int((r[2]==1).any()) for r in rr),no_match=sum(not(r[2]==1).any() for r in rr),mixed=sum(bool((r[2]==1).any() and (r[2]==0).any()) for r in rr),negative_pairs=sum(int((r[2]==0).sum()) for r in rr)))
 assert any(r['phase']=='selection' and (r['no_match'] or r['mixed']) for r in inventory),'No hard selection contexts'
 c.save(c.OUT/'inventory.json',inventory);c.save(c.OUT/'query_labels.json',labels);c.save(c.OUT/'collection_checks.json',checks);c.save(c.OUT/'collection_stats.json',statsall);print('COLLECTION COMPLETE',json.dumps(inventory,indent=2),flush=True)
if __name__=='__main__':main()
