import common as c
import json,argparse,gzip,collections,hashlib,copy

def main(phase,scene):
 plan=c.verify();c.setup();import torch,numpy as np
 from gap_tracker import Tracker
 from network import load,scorer
 from labels import owner
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);inp=next(r for r in plan['inputs'] if r['phase']==phase and r['sequence']==scene);info=inp['info'];assert c.sha(inp['cache'])==inp['cache_sha256'] and c.sha(inp['features'])==inp['features_sha256'] and c.sha(inp['GT'])==inp['GT_sha256'];z=np.load(inp['cache']);v=np.load(inp['features'])['reid'];gt=np.loadtxt(inp['GT'],delimiter=',',ndmin=2);byf={int(f):gt[gt[:,0]==f] for f in np.unique(gt[:,0])};memo={};groups=[];audits=[];seen=set();stats=[]
 natural=np.load(c.OUT/'long_groups'/f'{phase}_{scene}.npz')
 for i in range(len(natural['query'])):
  lo,hi=natural['offsets'][i:i+2];key=hashlib.sha256(json.dumps([scene,int(natural['meta'][i,0]),int(natural['meta'][i,2])]).encode()+b''.join(np.ascontiguousarray(x).tobytes() for x in [natural['pair'][lo:hi],natural['query'][i],natural['prior'][lo:hi],natural['labels'][lo:hi]])).hexdigest();seen.add(key)

 dropout=np.load(c.OUT/'aug_groups'/f'{phase}_{scene}.npz')
 for i in range(len(dropout['query'])):
  lo,hi=dropout['offsets'][i:i+2];key=hashlib.sha256(json.dumps([scene,int(dropout['meta'][i,0]),int(dropout['meta'][i,2])]).encode()+b''.join(np.ascontiguousarray(x).tobytes() for x in [dropout['pair'][lo:hi],dropout['query'][i],dropout['prior'][lo:hi],dropout['labels'][lo:hi]])).hexdigest();seen.add(key)
 z={k:z[k] for k in z.files}
 def rows(f):
  assert 1<=f<=info['validation_frames'];return byf.get(info['first_original_frame']+f-1,np.empty((0,9)))
 def own(f,b):
  key=(f,np.asarray(b,float).tobytes())
  if key not in memo:memo[key]=owner(b,rows(f))
  return memo[key]
 entry=next(e for e in plan['models'] if e['seed']==20261201);model,_=load(entry['path']);score=scorer(model)
 for offset,generator in [(o,g) for o in [0,8,16] for g in ['IoU','Learned']]:
  track=Tracker(info['fps'],generator,score if generator=='Learned' else None,max_low_gap=4);plain=Tracker(info['fps'],generator,score if generator=='Learned' else None,max_low_gap=4);snap=[];counts=collections.Counter();exports=[]
  def observe(frame,stage,pool,indices,pf,qf,mask,prior,allowed,gallery):
   if stage!='recovery':return
   for i,t in enumerate(pool):
    missing=frame-t.last_seen-1
    if not 2<=missing<=4 or not mask[i].any() or len(t.history)<2:continue
    jj=np.flatnonzero(mask[i]);allj=np.flatnonzero(allowed[i]);when=gallery[t.id][2];gh=next(h for h in reversed(t.history) if h[0]==when);snap.append(dict(frame=frame,tid=t.id,history=list(t.history),gallery=gh,p=pf[i,jj].copy(),q=qf[i].copy(),prior=prior[i,jj].astype(np.float32).copy(),indices=[int(indices[j]) for j in jj],all_indices=[int(indices[j]) for j in allj],missing=missing))
  track.observer=observe
  for f in range(1,info['validation_frames']+1):
   snap.clear();lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi].copy();vv=v[lo:hi];start=12+offset;block=(f-start)//48;centres={}
   if block>=0:
    position=f-(start+48*block);missing=2+block%3
    if 0<=position<missing:d=np.empty((0,5),np.float32);vv=np.empty((0,512),np.float32)
    elif position==missing:
     d[d[:,4]>=.6,4]=.4
     for source in track.tracks:
      if not source.confirmed or not 2<=f-source.last_seen-1<=4:continue
      prediction=copy.deepcopy(source.filter).predict();wh=source.box[2:]-source.box[:2];direction=[(-1.,0.),(1.,0.),(0.,-.5),(0.,.5)][(source.id+block+offset//8)%4];centres[source.id]=(prediction[:2]+prediction[2:])/2+np.asarray(direction)*wh
   out=track.update(d,vv,centres);ref=plain.update(d,vv,centres);a=np.asarray(out,float);b=np.asarray(ref,float);assert a.shape==b.shape and a.tobytes()==b.tobytes();exports.extend([[ff,tid,x,y,x2-x,y2-y,s,-1,-1,-1] for ff,tid,x,y,x2,y2,s in out])
   for q in snap:
    counts['raw_longgap_queries']+=1;hist=q['history'];assert all(h[0]<f for h in hist);anchor=None;anchor_pair=None
    for a,b in zip(hist[:-1],hist[1:]):
     if b[0]!=a[0]+1:continue
     ga,gb=own(a[0],a[1]),own(b[0],b[1])
     if ga is not None and ga==gb:anchor=ga;anchor_pair=[a,b];break
    if anchor is None:counts['no_clean_consecutive_anchor']+=1;continue
    if any(own(h[0],h[1])!=anchor for h in hist[-2:]):counts['recent_history_ambiguous_or_different']+=1;continue
    gallery=q['gallery']
    if own(gallery[0],gallery[1])!=anchor:counts['latest_gallery_ambiguous_or_different']+=1;continue
    current=rows(f);target=current[(current[:,1]==anchor)&(current[:,6]!=0)&(current[:,7]==1)]
    if len(target)!=1:counts['anchor_not_currently_annotated']+=1;continue
    owners={k:own(f,d[k,:4]) for k in q['all_indices']};labels=np.array([-1 if owners[k] is None else int(owners[k]==anchor) for k in q['indices']],np.int8)
    if not (labels>=0).any():counts['all_feature_candidates_unknown']+=1;continue
    if not (labels==1).any() and (any(g is None for g in owners.values()) or any(g==anchor for g in owners.values())):counts['no_match_not_proven']+=1;continue
    key=hashlib.sha256(json.dumps([scene,f,anchor]).encode()+b''.join(np.ascontiguousarray(x).tobytes() for x in [q['p'],q['q'],q['prior'],labels])).hexdigest()
    if key in seen:counts['duplicate_context']+=1;continue
    seen.add(key);groups.append(dict(p=q['p'],q=q['q'],prior=q['prior'],labels=labels,meta=[f,q['tid'],anchor,2,q['missing'],4]));audits.append(dict(generator=generator,simulated=True,motion_jitter=True,offset=offset,frame=f,source_GT=anchor,missing=q['missing'],source_track=q['tid'],anchor_frames=[h[0] for h in anchor_pair],anchor_boxes=[h[1].tolist() for h in anchor_pair],recent_frames=[h[0] for h in hist[-2:]],recent_boxes=[h[1].tolist() for h in hist[-2:]],gallery_frame=gallery[0],gallery_box=gallery[1].tolist(),candidate_boxes=[d[k,:4].tolist() for k in q['indices']],all_gate_boxes=[d[k,:4].tolist() for k in q['all_indices']],labels=labels.tolist()));counts['kept']+=1
   if f%100==0:print('COLLECT',phase,scene,generator,f,'kept',len(groups),flush=True)
  stats.append(dict(generator=generator,frames=info['validation_frames'],observer_plain_numeric_byte_exact=True,simulated=True,motion_jitter=True,offset=offset,counts=dict(counts)))
 path=c.OUT/'jitter_groups'/f'{phase}_{scene}.npz';path.parent.mkdir(parents=True,exist_ok=True)
 if groups:np.savez_compressed(path,pair=np.concatenate([r['p'] for r in groups]),query=np.stack([r['q'] for r in groups]),prior=np.concatenate([r['prior'] for r in groups]),labels=np.concatenate([r['labels'] for r in groups]),offsets=np.r_[0,np.cumsum([len(r['labels']) for r in groups])],meta=np.asarray([r['meta'] for r in groups],np.int64))
 else:np.savez_compressed(path,pair=np.empty((0,18),np.float32),query=np.empty((0,9),np.float32),prior=np.empty(0,np.float32),labels=np.empty(0,np.int8),offsets=np.array([0]),meta=np.empty((0,6),np.int64))
 with gzip.open(path.with_suffix('.audit.json.gz'),'wt') as h:json.dump(audits,h)
 row=dict(phase=phase,scene=scene,path=str(path.relative_to(c.OUT)),sha256=c.sha(path),groups=len(groups),positive_queries=sum(bool((r['labels']==1).any()) for r in groups),no_match_queries=sum(not bool((r['labels']==1).any()) for r in groups),mixed_queries=sum(bool((r['labels']==1).any() and (r['labels']==0).any()) for r in groups),GT_sha256=inp['GT_sha256'],new_images=0,simulated=True,motion_jitter=True,stats=stats);c.save(path.with_suffix('.json'),row);print('COLLECTION COMPLETE',phase,scene,len(groups),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--phase',required=True);p.add_argument('--scene',required=True);a=p.parse_args();main(a.phase,a.scene)
