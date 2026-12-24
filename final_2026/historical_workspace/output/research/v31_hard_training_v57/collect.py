import common as c
import numpy as np,torch,collections,json,hashlib
from tracker import Tracker
from network import load,scorer

def fingerprint(scene,frame,anchor,stage,p,q,y):
 h=hashlib.sha256(json.dumps([scene,int(frame),int(anchor),int(stage)]).encode())
 for a in [p,q,y.astype(np.int8)]:h.update(np.ascontiguousarray(a).tobytes())
 return h.hexdigest()
def main():
 plan=c.prepare();torch.set_num_threads(1);owner=c.module('v57_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;seen=set();blocks=set();groups=[];audit=[];runs=[]
 for e in plan['base_data']:
  with np.load(e['path']) as archive:z={k:archive[k] for k in archive.files}
  for i,meta in enumerate(z['meta']):
   a,b=z['offsets'][i:i+2];seen.add(fingerprint(e['scene'],meta[0],meta[2],meta[3],z['pair'][a:b],z['query'][i],z['labels'][a:b]))
 for e in plan['train_inputs']:
  scene=e['sequence'];frames=e['info']['validation_frames'];first=e['info']['first_original_frame'];assert first==1
  with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
  v=np.load(e['features'])['reid'];assert len(z['offsets'])==frames+1 and len(v)==len(z['boxes'])
  gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);owners={};lookup={};present={}
  for f in range(1,frames+1):
   lo,hi=z['offsets'][f-1:f+1];gg=gt[gt[:,0]==f];owners[f]=[owner(b[:4],gg) for b in z['boxes'][lo:hi]];lookup[f]={};present[f]=set(gg[(gg[:,6]!=0)&(gg[:,7]==1),1].astype(int))
   for b,o in zip(z['boxes'][lo:hi,:4],owners[f]):lookup[f][np.asarray(b,np.float64).tobytes()]=o
  def own(f,b):return lookup[f].get(np.asarray(b,np.float64).tobytes())
  for mi in plan['models']:
   m,_=load(mi['path']);before={k:v.clone() for k,v in m.state_dict().items()};fn=scorer(m);snaps=[];stats=collections.Counter()
   def observe(frame,stage,pool,indices,pf,qf,mask,prior,allowed,gallery):
    for i,t in enumerate(pool):
     if not mask[i].any() or len(t.history)<2:continue
     anchor=None
     for aa,bb in zip(t.history[:-1],t.history[1:]):
      a,b=own(aa[0],aa[1]),own(bb[0],bb[1])
      if a is not None and a==b:anchor=a;break
     if anchor is None:stats['unknown_anchor']+=1;continue
     when=gallery[t.id][2];gh=next(h for h in reversed(t.history) if h[0]==when)
     if own(when,gh[1])!=anchor:stats['gallery_unreliable_excluded']+=1;continue
     jj=np.flatnonzero(mask[i]);allj=np.flatnonzero(allowed[i]);snaps.append(dict(frame=frame,tid=t.id,anchor=anchor,stage=stage,indices=[indices[j] for j in jj],all_indices=[indices[j] for j in allj],pair=pf[i,jj].copy(),query=qf[i].copy(),gap=frame-t.last_seen-1))
   t=Tracker(e['info']['fps'],'Learned',fn,observer=observe,max_low_gap=4,gate_mode='baseline');plain=Tracker(e['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline')
   for f in range(1,frames+1):
    snaps.clear();lo,hi=z['offsets'][f-1:f+1];start=len(t.events);past={q.id:[own(h[0],h[1]) for h in q.history[-2:]] for q in t.tracks};a=np.asarray(t.update(z['boxes'][lo:hi],v[lo:hi]),float);b=np.asarray(plain.update(z['boxes'][lo:hi],v[lo:hi]),float);assert a.shape==b.shape and a.tobytes()==b.tobytes();chosen={(x['stage'],x['track_id']):x['det_index'] for x in t.events[start:] if x['stage']!='birth'};outowners={int(r[1]):own(f,r[2:6]) for r in a}
    for s in snaps:
     anchor=s['anchor']
     if anchor not in present[f]:stats['anchor_not_present_excluded']+=1;continue
     oo=[owners[f][k] for k in s['indices']];alloo=[owners[f][k] for k in s['all_indices']];y=np.array([-1 if o is None else int(o==anchor) for o in oo],np.int8);positive=bool((y==1).any());negative=bool((y==0).any())
     if not (y>=0).any() or (not positive and (None in alloo or anchor in alloo)):stats['uncertain_target_excluded']+=1;continue
     k=chosen.get((s['stage'],s['tid']));selected=owners[f][k] if k is not None else None
     kind='no_match' if not positive else 'wrong_person' if k is not None and selected is not None and selected!=anchor else 'mixed_person' if negative else 'missed_positive' if k is None else None
     if kind is None:continue
     if kind=='missed_positive' and any(tid!=s['tid'] and o==anchor and past.get(tid)==[anchor]*2 for tid,o in outowners.items()):stats['already_covered_excluded']+=1;continue
     stage={'high':0,'low':1,'recovery':2}[s['stage']];fp=fingerprint(scene,f,anchor,stage,s['pair'],s['query'],y);block=(scene,anchor,stage,kind,(f-1)//30)
     if fp in seen:stats['duplicate_excluded']+=1;continue
     if block in blocks:stats['temporal_cap_excluded']+=1;continue
     seen.add(fp);blocks.add(block);meta=[f,s['tid'],anchor,stage,s['gap']+1];groups.append((s['pair'],s['query'],y,meta));audit.append(dict(scene=scene,seed=mi['seed'],frame=f,GT=anchor,track=s['tid'],kind=kind,stage=s['stage'],gap=s['gap'],selected_owner=selected,candidate_owners=oo,labels=y.tolist(),fingerprint=fp));stats['added_'+kind]+=1
   assert all(torch.equal(v,before[k]) for k,v in m.state_dict().items());runs.append(dict(scene=scene,seed=mi['seed'],frames=frames,observer_exact=True,weights_unchanged=True,stats=dict(stats)));print('MINED',scene,mi['seed'],dict(stats),flush=True)
 assert groups,'No verified new contexts; stop rather than fabricate labels'
 path=c.OUT/'hard_train.npz';np.savez_compressed(path,pair=np.concatenate([r[0] for r in groups]),query=np.stack([r[1] for r in groups]),labels=np.concatenate([r[2] for r in groups]),offsets=np.r_[0,np.cumsum([len(r[2]) for r in groups])],meta=np.array([r[3] for r in groups]));c.save(c.OUT/'hard_audit.json',audit);c.save(c.OUT/'collection.json',dict(queries=len(groups),no_match=sum(not(r[2]==1).any() for r in groups),mixed=sum(int((r[2]==1).any() and (r[2]==0).any()) for r in groups),sha256=c.sha(path),kinds=dict(collections.Counter(x['kind'] for x in audit)),train_only=True,new_images=0,new_independent_people=False,runs=runs));print('COLLECTION COMPLETE',len(groups),flush=True)
if __name__=='__main__':main()
