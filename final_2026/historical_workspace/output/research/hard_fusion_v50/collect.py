import common as c
import numpy as np,torch,json,collections
from model import load,scorer
from tracker import Tracker
from logic import fingerprint,hard_kind,labels_from_owners

def main():
 p=c.prepare();torch.set_num_threads(1);owner=c.module('v50_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;seen=set();blocks=set();groups=[];audits=[];runs=[]
 for e in p['base_groups']:
  if e['phase']!='train':continue
  z=np.load(e['path'])
  for i in range(len(z['query'])):
   a,b=z['offsets'][i:i+2];seen.add(fingerprint(e['scene'],z['meta'][i],z['pair'][a:b],z['query'][i],z['labels'][a:b]))
 for e in p['inputs']:
  if e['phase']!='train':continue
  scene=e['sequence'];zz=np.load(e['cache']);z={k:zz[k] for k in zz.files};zz.close();v=np.load(e['features'])['reid'];gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);first=e['info']['first_original_frame'];frames=e['info']['validation_frames'];owners={};lookup={};present={}
  for f in range(1,frames+1):
   lo,hi=z['offsets'][f-1:f+1];gg=gt[gt[:,0]==first+f-1];owners[f]=[owner(b[:4],gg) for b in z['boxes'][lo:hi]];present[f]=set(gg[(gg[:,6]!=0)&(gg[:,7]==1),1].astype(int));lookup[f]={}
   for b,o in zip(z['boxes'][lo:hi,:4],owners[f]):lookup[f].setdefault(np.asarray(b,np.float64).tobytes(),o)
  def own(f,box):return lookup[f].get(np.asarray(box,np.float64).tobytes())
  for mi in p['models']:
   m,_=load(mi['path']);predict=scorer(m);snaps=[];stats=collections.Counter();before_weights={k:x.clone() for k,x in m.state_dict().items()}
   def observer(frame,stage,pool,indices,pf,qf,mask,prior,allowed,gallery):
    for i,t in enumerate(pool):
     if not mask[i].any() or len(t.history)<2:continue
     recent=[own(h[0],h[1]) for h in t.history[-2:]]
     if recent[0] is None or recent[0]!=recent[1]:continue
     when=gallery[t.id][2];gh=next(h for h in reversed(t.history) if h[0]==when)
     if own(when,gh[1])!=recent[0]:continue
     jj=np.flatnonzero(mask[i]);allj=np.flatnonzero(allowed[i]);snaps.append(dict(frame=frame,tid=t.id,anchor=recent[0],stage=stage,indices=[indices[j] for j in jj],all_indices=[indices[j] for j in allj],pair=pf[i,jj].copy(),query=qf[i].copy(),missing=frame-t.last_seen-1))
   t=Tracker(e['info']['fps'],'Learned',predict,observer=observer,max_low_gap=4,gate_mode='motion_appearance');plain=Tracker(e['info']['fps'],'Learned',predict,max_low_gap=4,gate_mode='motion_appearance')
   for f in range(1,frames+1):
    snaps.clear();lo,hi=z['offsets'][f-1:f+1];start=len(t.events);past={q.id:[own(h[0],h[1]) for h in q.history[-2:]] for q in t.tracks};a=np.asarray(t.update(z['boxes'][lo:hi],v[lo:hi]),float);b=np.asarray(plain.update(z['boxes'][lo:hi],v[lo:hi]),float);assert a.shape==b.shape and a.tobytes()==b.tobytes();chosen={(q['stage'],q['track_id']):q['det_index'] for q in t.events[start:] if q['stage']!='birth'};outowners={int(r[1]):own(f,r[2:6]) for r in a}
    for s in snaps:
     if s['anchor'] not in present[f]:continue
     oo=[owners[f][k] for k in s['indices']];allowners=[owners[f][k] for k in s['all_indices']];y=labels_from_owners(oo,allowners,s['anchor'])
     if y is None:stats['unknown_no_match_excluded']+=1;continue
     k=chosen.get((s['stage'],s['tid']));selected_owner=owners[f][k] if k is not None else None;kind=hard_kind(y,selected_owner,s['anchor'],k is not None)
     if kind is None:continue
     stats['hard_before_dedup']+=1
     if kind=='missed_positive' and any(tid!=s['tid'] and o==s['anchor'] and past.get(tid)==[s['anchor']]*2 for tid,o in outowners.items()):stats['already_covered']+=1;continue
     meta=np.array([f,s['tid'],s['anchor'],s['missing'],{'high':0,'low':1,'recovery':2}[s['stage']]],np.int64);fp=fingerprint(scene,meta,s['pair'],s['query'],y);block=(scene,s['anchor'],s['stage'],(f-1)//30,kind)
     if fp in seen:stats['exact_duplicate']+=1;continue
     if block in blocks:stats['temporal_block_cap']+=1;continue
     seen.add(fp);blocks.add(block);groups.append((s['pair'],s['query'],y,meta));audits.append(dict(scene=scene,seed=mi['seed'],local_frame=f,original_frame=first+f-1,source_track=s['tid'],source_GT=s['anchor'],stage=s['stage'],missing=s['missing'],kind=kind,selected_owner=selected_owner,candidate_owners=oo,labels=y.tolist(),candidate_indices=s['indices'],candidate_boxes=z['boxes'][lo:hi][s['indices'],:4].tolist(),fingerprint=fp));stats['added_'+kind]+=1
   assert all(torch.equal(x,before_weights[k]) for k,x in m.state_dict().items());runs.append(dict(scene=scene,seed=mi['seed'],frames=frames,observer_exact=True,model_unchanged=True,stats=dict(stats)));print('MINED',scene,mi['seed'],dict(stats),flush=True)
 assert groups,'No hard contexts collected; do not train on an empty pool'
 dest=c.OUT/'hard_train.npz';dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest,pair=np.concatenate([g[0] for g in groups]),query=np.stack([g[1] for g in groups]),labels=np.concatenate([g[2] for g in groups]),offsets=np.r_[0,np.cumsum([len(g[2]) for g in groups])],meta=np.stack([g[3] for g in groups]));c.save(c.OUT/'hard_audit.json',audits);c.save(c.OUT/'collection.json',dict(rows=len(groups),sha256=c.sha(dest),training_scenes_only=True,kind_counts=dict(collections.Counter(a['kind'] for a in audits)),unique_scene_GT=len({(a['scene'],a['source_GT']) for a in audits}),temporal_blocks=len(blocks),not_independent_identities=True,runs=runs));print('MINING COMPLETE',len(groups),flush=True)
if __name__=='__main__':main()
