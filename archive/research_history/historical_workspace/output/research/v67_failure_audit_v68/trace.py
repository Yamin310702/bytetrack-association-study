"""Post-hoc observational audit. Frozen V67 outputs must be reproduced exactly.
GT is read only by observers, never by the scoring/assignment function.
Two scorers are compared on each identical stage state to isolate score effects.
"""
import boot
from boot import c,OUT
import torch,numpy as np,json,csv,collections
from network import load as load_base,scorer as base_scorer
from fusion import load as load_fusion,scorer
from features import assign,PAIR_NAMES,QUERY_NAMES

def main():
 p=c.verify();torch.set_num_threads(1)
 Tracker=c.module('v68_original_tracker',c.ROOT/'selective_gap_gate_v48/tracker.py').Tracker
 owner=c.module('v68_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner
 with (c.OUT/'tracking/external/CLEAR_matches.csv').open() as h:
  hits={(r['variant'],r['sequence'],int(r['frame']),int(r['track_id'])):r for r in csv.DictReader(h)}
 seqs=json.loads((c.OUT/'readiness.json').read_text())['sequences'];checks=[];firsts=[];allstats=[]
 with (OUT/'events.csv').open('w',newline='') as ef,(OUT/'changed_queries.jsonl').open('w') as qh:
  ew=None
  for seed in p['seeds']:
   b,_=load_base(next(r['path'] for r in p['models'] if r['seed']==seed and r['method']=='E4_baseline'))
   a,_=load_fusion(next(r['path'] for r in p['models'] if r['seed']==seed and r['method']=='adaptive_original_IoU'))
   assert all(torch.equal(v,a.base.state_dict()[k]) for k,v in b.state_dict().items())
   funcs={'E4_baseline':base_scorer(b),'adaptive_original_IoU':scorer(a)}
   for s in seqs:
    seq=s['sequence'];cp=c.OUT/'cache'/f's{seed}'/f'{seq}.npz'
    with np.load(cp) as zz:z={k:zz[k] for k in zz.files}
    gt=np.loadtxt(c.DATA/'train'/seq/'gt/gt.txt',delimiter=',',ndmin=2)
    gg={f:gt[gt[:,0]==f] for f in range(1,s['frames']+1)};owncache={}
    def own(f,box):
     key=(int(f),np.asarray(box,np.float64).tobytes())
     if key not in owncache:owncache[key]=owner(box,gg[int(f)])
     return owncache[key]
    snapshots={method:{} for method in funcs};stats=collections.Counter();trackers={};exports={method:[] for method in funcs}
    def observer(method):
     def observe(f,stage,pool,indices,pf,qf,mask,prior,allowed,gallery):
      with torch.no_grad():
       bp,bn=b(torch.from_numpy(pf),torch.from_numpy(qf));ap,an,dd=a(torch.from_numpy(pf),torch.from_numpy(qf),True)
      rb=prior.copy();ra=prior.copy();rb[mask]+=(bp.numpy()-bn.numpy()[:,None])[mask];ra[mask]+=(ap.numpy()-an.numpy()[:,None])[mask]
      mb=dict(assign(rb,allowed));ma=dict(assign(ra,allowed));actual=mb if method=='E4_baseline' else ma
      for i,t in enumerate(pool):
       src=[own(ff,box) for ff,box,_ in t.history[-2:]];when=gallery[t.id][2] if t.id in gallery else None
       gh=next((h for h in t.history if h[0]==when),None) if when is not None else None
       go=own(when,gh[1]) if gh is not None else None
       source=src[0] if len(src)==2 and src[0] is not None and src[0]==src[1]==go else None
       prev=hits.get((method+'_s'+str(seed),seq,t.last_seen,t.id));prevgt=int(prev['gt_id']) if prev else None
       changed=mb.get(i)!=ma.get(i);stats[(stage,'queries')]+=1;stats[(stage,'changed_queries')]+=int(changed)
       edges=[]
       for j in np.flatnonzero(allowed[i]):
        k=indices[j];target=own(f,d[k,:4]);learned=bool(mask[i,j])
        edge=dict(det_index=k,target_GT=target,det_box=d[k,:4].tolist(),base_reward=float(rb[i,j]),adaptive_reward=float(ra[i,j]),learned_edge=learned,IoU=float(pf[i,j,2]) if learned else None,cosine=float(pf[i,j,0]) if learned else None,alpha=float(dd['alpha'][i,j]) if learned else None,motion=float(dd['motion'][i,j]) if learned else None,appearance=float(dd['appearance'][i,j]) if learned else None,no_match_delta=float(dd['no_match_delta'][i]) if learned else None,delta=float(dd['delta'][i,j]) if learned else 0.,pair_features=pf[i,j].tolist(),query_features=qf[i].tolist())
        edges.append(edge)
        snapshots[method][(stage,t.id,k)]=dict(source_GT=source,last_GT=src[-1],gallery_GT=go,last_native_GT=prevgt,source_last_frame=t.last_seen,base_det=indices[mb[i]] if i in mb else None,adaptive_det=indices[ma[i]] if i in ma else None,same_state_assignment_changed=changed,**edge)
       if changed:
        qh.write(json.dumps(dict(seed=seed,sequence=seq,method=method,frame=f,stage=stage,track_id=t.id,gap=f-t.last_seen-1,source_GT=source,last_GT=src[-1],gallery_GT=go,last_native_GT=prevgt,base_det=indices[mb[i]] if i in mb else None,adaptive_det=indices[ma[i]] if i in ma else None,edges=edges))+'\n')
     return observe
    for method in funcs:trackers[method]=Tracker(s['fps'],'Learned',funcs[method],observer=observer(method),max_low_gap=4,gate_mode='baseline')
    first=None
    for f in range(1,s['frames']+1):
     lo,hi=z['offsets'][f-1:f+1];d=np.asarray(z['boxes'][lo:hi],float);v=z['reid'][lo:hi];current={}
     for method,t in trackers.items():
      snapshots[method].clear();start=len(t.events);rows=t.update(d,v);current[method]=np.asarray(rows,float);exports[method].extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in rows])
      for ev in t.events[start:]:
       if ev['stage']=='birth':continue
       hit=hits.get((method+'_s'+str(seed),seq,f,ev['track_id']));ss=snapshots[method].get((ev['stage'],ev['track_id'],ev['det_index']),{})
       row=dict(seed=seed,sequence=seq,method=method,frame=f,track_id=ev['track_id'],stage=ev['stage'],gap=ev.get('elapsed',1)-1,det_index=ev['det_index'],IoU=ev['IoU'],det_score=float(d[ev['det_index'],4]),native_GT=int(hit['gt_id']) if hit else None,native_IDSW=bool(hit and hit['IDSW']=='True'))
       for k in ['source_GT','last_GT','gallery_GT','last_native_GT','source_last_frame','target_GT','base_det','adaptive_det','same_state_assignment_changed','base_reward','adaptive_reward','learned_edge','cosine','alpha','motion','appearance','no_match_delta','delta']:row[k]=ss.get(k)
       row['strict_identity']='uncertain' if row['source_GT'] is None or row['target_GT'] is None else 'same_person' if row['source_GT']==row['target_GT'] else 'wrong_person'
       if ew is None:ew=csv.DictWriter(ef,fieldnames=list(row));ew.writeheader()
       ew.writerow(row)
     x,y=current.values()
     if first is None and (x.shape!=y.shape or x.tobytes()!=y.tobytes()):first=f
    for method in funcs:
     path=c.OUT/'tracking/external/MOT17/trackers'/f'{method}_s{seed}'/'data'/f'{seq}.txt';archive=np.loadtxt(path,delimiter=',',ndmin=2);out=np.asarray(exports[method]);assert archive.shape==out.shape and archive.tobytes()==out.tobytes()
     checks.append(dict(seed=seed,sequence=seq,method=method,observed_archive_exact=True,frames=s['frames']))
    firsts.append(dict(seed=seed,sequence=seq,first_output_divergence=first));allstats.extend(dict(seed=seed,sequence=seq,stage=k[0],quantity=k[1],count=v) for k,v in stats.items());print('AUDIT',seed,seq,'first divergence',first,flush=True)
 c.save(OUT/'trace_checks.json',checks);c.save(OUT/'first_divergences.json',firsts);c.write(OUT/'query_stats.csv',allstats);c.save(OUT/'feature_names.json',dict(pair=PAIR_NAMES,query=QUERY_NAMES));c.verify()
 print('TRACE COMPLETE',flush=True)
if __name__=='__main__':main()
