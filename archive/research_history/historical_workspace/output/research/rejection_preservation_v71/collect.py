import common as c
import torch,numpy as np,json,pickle,collections,hashlib
from fusion import load,scorer
from mining import anchor
def main():
 p=c.verify();torch.set_num_threads(1);T=c.module('v71_collector',c.ROOT/'selective_gap_gate_v48/tracker.py').Tracker;owner=c.module('v71_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;seen=set();blocks=set();groups={'train':[],'selection':[]};checks=[];stats=collections.Counter()
 for e in p['full_inputs']:
  seq=e['sequence'];n=e['info']['validation_frames'];boundary=p['train_boundaries'][seq];gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,n+1)}
  for seed in p['seeds']:
   cp=next(r for r in p['cached_E4'] if r['seed']==seed and r['sequence']==seq);assert c.sha(cp['path'])==cp['sha256']
   with np.load(cp['path']) as zz:z={k:zz[k] for k in zz.files}
   owners={};lookup={}
   for f in range(1,n+1):
    lo,hi=z['offsets'][f-1:f+1];owners[f]=[owner(b[:4],gg[f]) for b in z['boxes'][lo:hi]];lookup[f]={np.asarray(b[:4],np.float64).tobytes():g for b,g in zip(z['boxes'][lo:hi],owners[f])}
   def own(f,b):return lookup[int(f)].get(np.asarray(b,np.float64).tobytes())
   teacher,_=load(next(r['path'] for r in p['start_models'] if r['seed']==seed));old69,_=load(next(r['path'] for r in p['V69_models'] if r['seed']==seed))
   for gen,model in [('V66',teacher),('V69',old69)]:
    snaps=[]
    def observe(f,stage,pool,indices,pf,qf,mask,prior,allowed,gallery):
     with torch.no_grad():a,b=teacher(torch.from_numpy(pf),torch.from_numpy(qf))
     reward=prior.copy();reward[mask]+=(a.numpy()-b.numpy()[:,None])[mask];reject_rows=np.max(np.where(allowed,reward,-np.inf),axis=1)<=0
     if not (reject_rows&mask.any(1)).any():return
     anchors=[];details=[]
     for t in pool:
      if len(t.history)<2 or t.id not in gallery:anchors.append(None);details.append(None);continue
      when=gallery[t.id][2];gh=next((h for h in t.history if h[0]==when),None);a=anchor(dict(history=t.history,gallery_frame=when,gallery_box=gh[1] if gh else None),own);anchors.append(a['strict'] if a['strict'] is not None else a['historical']);details.append(a)
     oo=[owners[f][k] for k in indices];labels=np.full(mask.shape,-1,np.int8)
     for i,g in enumerate(anchors):
      if g is None:continue
      for j in np.flatnonzero(mask[i]):
       if oo[j] is not None:labels[i,j]=int(g==oo[j])
      if not(labels[i]==1).any() and any(oo[j] is None for j in np.flatnonzero(allowed[i])):labels[i]=-1
     # Separate edge owner labels from safe row-CE labels: unknown rows never become no-match GT labels.
     edge_labels=np.full(mask.shape,-1,np.int8)
     for i,g in enumerate(anchors):
      if g is not None:
       for j in np.flatnonzero(mask[i]):
        if oo[j] is not None:edge_labels[i,j]=int(g==oo[j])
     protected=mask&reject_rows[:,None]&(edge_labels!=1)
     if not protected.any():return
     snaps.append(dict(scene=seq,seed=seed,generator=gen,frame=f,stage=stage,pair=pf.copy(),query=qf.copy(),prior=prior.copy(),mask=mask.copy(),allowed=allowed.copy(),labels=labels,edge_labels=edge_labels,teacher_reward=reward,teacher_reject_rows=reject_rows,protected=protected,known_negative=protected&(edge_labels==0),unknown=protected&(edge_labels<0),exempt_positive=mask&reject_rows[:,None]&(edge_labels==1),anchor_GT=anchors,target_GT=oo,anchor_details=details,track_ids=[t.id for t in pool],det_indices=list(indices)))
    fn=scorer(model);t=T(e['info']['fps'],'Learned',fn,observer=observe,max_low_gap=4,gate_mode='baseline');plain=T(e['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline')
    for f in range(1,n+1):
     snaps.clear();lo,hi=z['offsets'][f-1:f+1];a=np.asarray(t.update(z['boxes'][lo:hi],z['reid'][lo:hi]));b=np.asarray(plain.update(z['boxes'][lo:hi],z['reid'][lo:hi]));assert a.shape==b.shape and a.tobytes()==b.tobytes();phase='train' if f<=boundary else 'selection'
     for r in snaps:
      h=hashlib.sha256((seq+str(f)+r['stage']).encode())
      for name in ['pair','query','labels','protected','edge_labels']:h.update(r[name].tobytes())
      fp=h.hexdigest();block=(seq,gen,r['stage'],bool(r['known_negative'].any()),(f-1)//5)
      if fp in seen or block in blocks:continue
      seen.add(fp);blocks.add(block);r['fingerprint']=fp;groups[phase].append(r);stats[phase+'_groups']+=1
      for name in ['protected','known_negative','unknown','exempt_positive']:stats[phase+'_'+name]+=int(r[name].sum())
    checks.append(dict(sequence=seq,seed=seed,generator=gen,frames=n,observer_plain_exact=True));print('COLLECT',seq,seed,gen,dict(stats),flush=True)
 for phase,rr in groups.items():
  assert sum(int(r['known_negative'].sum()) for r in rr)>0,'No known negative preservation examples: '+phase
  with (c.OUT/(phase+'_reject.pkl')).open('wb') as h:pickle.dump(rr,h,protocol=5)
  c.save(c.OUT/(phase+'_metadata.json'),[dict(scene=r['scene'],seed=r['seed'],generator=r['generator'],frame=r['frame'],stage=r['stage'],fingerprint=r['fingerprint'],known_negative=int(r['known_negative'].sum()),unknown=int(r['unknown'].sum()),exempt_positive=int(r['exempt_positive'].sum())) for r in rr])
 c.save(c.OUT/'collection_stats.json',dict(stats));c.save(c.OUT/'collection_checks.json',checks);c.save(c.OUT/'collection_lock.json',{phase:c.sha(c.OUT/(phase+'_reject.pkl')) for phase in groups});c.verify();print('COLLECTION COMPLETE',flush=True)
if __name__=='__main__':main()
