import common as c
import torch,numpy as np,json,collections,pickle,hashlib
from network import load as load_base,scorer as base_scorer
from fusion import load as load_fusion,scorer
from mining import anchor

def main():
 p=c.verify();torch.set_num_threads(1);T=c.module('v69_original_tracker',c.ROOT/'selective_gap_gate_v48/tracker.py').Tracker;owner=c.module('v69_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;seen=set();blocks=set();groups={'train':[],'selection':[]};checks=[];counts=collections.Counter()
 for e in p['full_inputs']:
  seq=e['sequence'];n=e['info']['validation_frames'];boundary=p['train_boundaries'][seq];gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f] for f in range(1,n+1)}
  for seed in p['seeds']:
   ce=next(x for x in p['cached_E4'] if x['sequence']==seq and x['seed']==seed);assert c.sha(ce['path'])==ce['sha256']
   with np.load(ce['path']) as zz:z={k:zz[k] for k in zz.files}
   oo={};lookup={}
   for f in range(1,n+1):
    lo,hi=z['offsets'][f-1:f+1];oo[f]=[owner(b[:4],gg[f]) for b in z['boxes'][lo:hi]];lookup[f]={np.asarray(b[:4],np.float64).tobytes():g for b,g in zip(z['boxes'][lo:hi],oo[f])}
   def own(f,b):return lookup[int(f)].get(np.asarray(b,np.float64).tobytes())
   base,_=load_base(next(x['path'] for x in p['rank_models'] if x['seed']==seed));ad,_=load_fusion(next(x['path'] for x in p['start_models'] if x['seed']==seed))
   for gen,fn in [('V31',base_scorer(base)),('V66',scorer(ad))]:
    snaps=[]
    def observe(f,stage,pool,indices,pf,qf,mask,prior,allowed,gallery):
     if not ((mask.sum(0)>=2).any() or (mask.sum(1)>=2).any()):return
     anchors=[];details=[]
     for t in pool:
      if len(t.history)<2 or t.id not in gallery:anchors.append(None);details.append(None);continue
      when=gallery[t.id][2];gh=next((h for h in t.history if h[0]==when),None);ss=dict(history=[(ff,b.copy(),sc) for ff,b,sc in t.history],gallery_frame=when,gallery_box=gh[1].copy() if gh else None);a=anchor(ss,own);anchors.append(a['strict'] if a['strict'] is not None else a['historical']);details.append(a)
     owners=[oo[f][k] for k in indices];yy=np.full(mask.shape,-1,np.int8)
     for i,g in enumerate(anchors):
      if g is None:continue
      for j in np.flatnonzero(mask[i]):
       if owners[j] is not None:yy[i,j]=int(g==owners[j])
      if not(yy[i]==1).any() and any(owners[j] is None for j in np.flatnonzero(allowed[i])):yy[i]=-1
     coly=np.full(mask.shape,-1,np.int8);cols=np.zeros(len(indices),bool)
     for j,g in enumerate(owners):
      if g is None or mask[:,j].sum()<2:continue
      known=[i for i in np.flatnonzero(mask[:,j]) if anchors[i] is not None]
      if len({anchors[i] for i in known})<2:continue
      for i in known:coly[i,j]=int(anchors[i]==g)
      if (coly[:,j]==1).any() or all(anchors[i] is not None for i in np.flatnonzero(allowed[:,j])):cols[j]=True
     ambiguous=np.zeros(mask.shape,bool)
     for i in range(len(pool)):
      jj=np.flatnonzero(mask[i]);owners_known=[owners[j] for j in jj if owners[j] is not None];duplicates={g for g,v in collections.Counter(owners_known).items() if v>=2}
      for j in jj:ambiguous[i,j]=(owners[j] is None or owners[j] in duplicates or (len(jj)>=2 and abs(float(pf[i,j,13]))<=.05) or (mask[:,j].sum()>=2 and abs(float(pf[i,j,14]))<=.05))
     if not (cols.any() or (ambiguous&mask).any()):return
     snaps.append(dict(scene=seq,seed=seed,generator=gen,frame=f,stage=stage,pair=pf.copy(),query=qf.copy(),mask=mask.copy(),allowed=allowed.copy(),prior=prior.copy(),labels=yy,column_labels=coly,column_valid=cols,ambiguous=ambiguous,anchor_GT=anchors,target_GT=owners,anchor_details=details,track_ids=[t.id for t in pool],det_indices=list(indices)))
    t=T(e['info']['fps'],'Learned',fn,observer=observe,max_low_gap=4,gate_mode='baseline');plain=T(e['info']['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline')
    for f in range(1,n+1):
     snaps.clear();lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi];a=np.asarray(t.update(d,v));b=np.asarray(plain.update(d,v));assert a.shape==b.shape and a.tobytes()==b.tobytes();phase='train' if f<=boundary else 'selection'
     for r in snaps:
      counts[phase+'_seen']+=1;h=hashlib.sha256(seq.encode()+str(f).encode()+r['stage'].encode())
      for k in ['pair','query','labels','column_labels','mask']:h.update(r[k].tobytes())
      fp=h.hexdigest();block=(seq,gen,r['stage'],bool(r['column_valid'].any()),(f-1)//5)
      if fp in seen or block in blocks:continue
      seen.add(fp);blocks.add(block);r['fingerprint']=fp;groups[phase].append(r);counts[phase+'_groups']+=1;counts[phase+'_rival_columns']+=int(r['column_valid'].sum());counts[phase+'_ambiguous_edges']+=int((r['ambiguous']&r['mask']).sum());counts[phase+'_known_negative_edges']+=int((r['labels']==0).sum());counts[phase+'_unknown_edges']+=int((r['mask']&(r['labels']<0)).sum())
    checks.append(dict(sequence=seq,seed=seed,generator=gen,frames=n,observer_plain_exact=True));print('COLLECT',seq,seed,gen,dict(counts),flush=True)
 for phase,rows in groups.items():
  assert any(r['column_valid'].any() for r in rows),'No rival columns: '+phase
  with (c.OUT/(phase+'_groups.pkl')).open('wb') as h:pickle.dump(rows,h,protocol=5)
  c.save(c.OUT/(phase+'_metadata.json'),[dict(scene=r['scene'],seed=r['seed'],generator=r['generator'],frame=r['frame'],stage=r['stage'],fingerprint=r['fingerprint'],rival_columns=int(r['column_valid'].sum()),ambiguous_edges=int((r['ambiguous']&r['mask']).sum()),anchor_GT=r['anchor_GT'],target_GT=r['target_GT']) for r in rows])
 c.save(c.OUT/'collection_stats.json',dict(counts));c.save(c.OUT/'collection_checks.json',checks);c.save(c.OUT/'collection_lock.json',{phase:c.sha(c.OUT/(phase+'_groups.pkl')) for phase in groups});c.verify();print('COLLECTION COMPLETE',flush=True)
if __name__=='__main__':main()
