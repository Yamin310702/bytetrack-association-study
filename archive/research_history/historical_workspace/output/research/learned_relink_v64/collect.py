import common as c
import numpy as np,torch,collections,json,hashlib
from network import load,scorer
from relink_tracker import Tracker
def fingerprint(scene,frame,anchor,p,q,y):
 h=hashlib.sha256(json.dumps([scene,int(frame),int(anchor)]).encode())
 for a in [p,q,y.astype(np.int8)]:h.update(np.ascontiguousarray(a).tobytes())
 return h.hexdigest()
def main():
 p=c.prepare();torch.set_num_threads(1);owner=c.module('v64_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;inventory=[];all_audit=[]
 for phase,entries in [('train',p['train_inputs']),('selection',p['selection_inputs'])]:
  seen=set();blocks=set()
  if phase=='train':
   for e in p['base_data']:
    with np.load(e['path']) as z:
     for i,meta in enumerate(z['meta']):
      a,b=z['offsets'][i:i+2];seen.add(fingerprint(e['scene'],meta[0],meta[2],z['pair'][a:b],z['query'][i],z['labels'][a:b]))
  for e in entries:
   scene=e['sequence'];frames=e['info']['validation_frames'];first=e['info']['first_original_frame'];assert first==1;groups=[];stats=collections.Counter();runs=[]
   with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
   with np.load(e['features']) as zz:v=zz['reid'].copy()
   assert len(v)==len(z['boxes']) and len(z['offsets'])==frames+1
   gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);lookup={};owners={};present={}
   for f in range(1,frames+1):
    a,b=z['offsets'][f-1:f+1];gg=gt[gt[:,0]==f];owners[f]=[owner(x[:4],gg) for x in z['boxes'][a:b]];lookup[f]={np.asarray(box[:4],np.float64).tobytes():o for box,o in zip(z['boxes'][a:b],owners[f])};present[f]=set(gg[(gg[:,6]!=0)&(gg[:,7]==1),1].astype(int))
   def own(f,b):return lookup[f].get(np.asarray(b,np.float64).tobytes())
   for mi in p['rank_models']:
    m,_=load(mi['path']);before={k:x.clone() for k,x in m.state_dict().items()};fn=scorer(m);snaps=[]
    def observe(frame,stage,pool,indices,pf,qf,mask,prior,allowed,gallery):
     if stage!='relink' or (phase=='selection' and frame<e['selection_first_frame']):return
     for i,t in enumerate(pool):
      if not mask[i].any():continue
      jj=np.flatnonzero(mask[i]);when=gallery[t.id][2];gh=next((h for h in reversed(t.history) if h[0]==when),None)
      # Copy GT-free data only; labels applied AFTER update/assignment below.
      snaps.append(dict(frame=frame,track=t.id,gap=frame-t.last_seen-1,recent=[(h[0],h[1].copy()) for h in t.history[-2:]],gallery=None if gh is None else (when,gh[1].copy()),indices=[indices[j] for j in jj],pair=pf[i,jj].copy(),query=qf[i].copy()))
    t=Tracker(e['info']['fps'],'Learned',fn,observer=observe,max_low_gap=4,relink_enabled=True);plain=Tracker(e['info']['fps'],'Learned',fn,max_low_gap=4,relink_enabled=True)
    for f in range(1,frames+1):
     snaps.clear();a,b=z['offsets'][f-1:f+1];start=len(t.events);out=np.asarray(t.update(z['boxes'][a:b],v[a:b]),float);ref=np.asarray(plain.update(z['boxes'][a:b],v[a:b]),float);assert out.shape==ref.shape and out.tobytes()==ref.tobytes();chosen={x['track_id']:x['det_index'] for x in t.events[start:] if x['stage']=='relink'}
     for ss in snaps:
      stats['observed_queries']+=1;oo=[own(ff,bb) for ff,bb in ss['recent']];gallery_owner=own(*ss['gallery']) if ss['gallery'] is not None else None
      if len(oo)!=2 or oo[0] is None or oo[0]!=oo[1] or oo[0]!=gallery_owner:stats['uncertain_source_excluded']+=1;continue
      anchor=oo[0]
      if anchor not in present[f]:stats['anchor_not_currently_annotated_excluded']+=1;continue
      co=[owners[f][k] for k in ss['indices']];y=np.array([-1 if o is None else int(o==anchor) for o in co],np.int8);pos=bool((y==1).any())
      if not (y>=0).any() or (not pos and any(o is None for o in co)):stats['uncertain_target_excluded']+=1;continue
      fp=fingerprint(scene,f,anchor,ss['pair'],ss['query'],y);kind='positive' if pos else 'no_match';block=(scene,anchor,kind,(f-1)//30)
      if fp in seen:stats['exact_duplicate_excluded']+=1;continue
      if phase=='train' and block in blocks:stats['temporal_cap_excluded']+=1;continue
      seen.add(fp);blocks.add(block);groups.append((ss['pair'],ss['query'],y,[f,ss['track'],anchor,3,ss['gap']+1]));stats['added_'+kind]+=1;stats['added_mixed']+=int(pos and (y==0).any());selected=chosen.get(ss['track']);all_audit.append(dict(phase=phase,scene=scene,seed=mi['seed'],frame=f,source_track=ss['track'],anchor_GT=anchor,gap=ss['gap'],candidate_indices=ss['indices'],candidate_owners=co,labels=y.tolist(),kind=kind,selected_det=selected,selected_owner=owners[f][selected] if selected is not None else None,fingerprint=fp,source_recent_owners=oo,source_gallery_owner=gallery_owner))
    assert all(torch.equal(x,before[k]) for k,x in m.state_dict().items());runs.append(dict(seed=mi['seed'],observer_vs_plain_exact=True,weights_unchanged=True,frames=frames));print('COLLECT',phase,scene,mi['seed'],dict(stats),flush=True)
   path=c.OUT/'groups'/f'{phase}_{scene}.npz';path.parent.mkdir(parents=True,exist_ok=True)
   if groups:np.savez_compressed(path,pair=np.concatenate([g[0] for g in groups]),query=np.stack([g[1] for g in groups]),labels=np.concatenate([g[2] for g in groups]),offsets=np.r_[0,np.cumsum([len(g[2]) for g in groups])],meta=np.array([g[3] for g in groups]))
   row=dict(phase=phase,scene=scene,path=str(path) if groups else None,sha256=c.sha(path) if groups else None,queries=len(groups),stats=dict(stats),runs=runs);inventory.append(row)
   c.save(c.OUT/'collection_progress.json',inventory)
 assert sum(x['queries'] for x in inventory if x['phase']=='train')>0,'No proven training contexts: stop'
 assert sum(x['queries'] for x in inventory if x['phase']=='selection')>0,'No proven new selection contexts: stop'
 c.save(c.OUT/'inventory.json',inventory);c.save(c.OUT/'query_audit.json',all_audit);print('COLLECTION COMPLETE',[(x['phase'],x['scene'],x['queries']) for x in inventory],flush=True)
if __name__=='__main__':main()
