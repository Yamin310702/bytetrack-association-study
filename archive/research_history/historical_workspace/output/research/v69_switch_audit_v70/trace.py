"""Observe frozen V66/V69 and score each same-state graph under both models."""
from boot import c,OUT,OLD,NEW
import torch,numpy as np,json,csv,collections
from fusion import load,scorer
from features import assign,PAIR_NAMES,QUERY_NAMES
def main():
 p=c.verify();torch.set_num_threads(1);T=c.module('v70_tracker',c.ROOT/'selective_gap_gate_v48/tracker.py').Tracker;owner=c.module('v70_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;root=c.OUT/'tracking/validation_development_half'
 with (root/'CLEAR_matches.csv').open() as h:hits={(r['variant'],r['sequence'],int(r['frame']),int(r['track_id'])):r for r in csv.DictReader(h)}
 checks=[];firsts=[]
 with (OUT/'events.csv').open('w',newline='') as eh,(OUT/'changed_queries.jsonl').open('w') as qh:
  ew=None
  for seed in p['seeds']:
   old,_=load(next(r['path'] for r in p['start_models'] if r['seed']==seed));new,_=load(c.OUT/'models'/NEW/f's{seed}'/'best.pt');assert all(torch.equal(v,new.base.state_dict()[k]) for k,v in old.base.state_dict().items());models={OLD:old,NEW:new}
   for e in [r for r in p['inputs'] if r['seed']==seed]:
    seq=e['sequence'];info=e['info'];offset=info['first_original_frame']-1
    with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
    gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f+offset] for f in range(1,info['validation_frames']+1)};cache={}
    def own(f,box):
     key=(int(f),np.asarray(box,np.float64).tobytes())
     if key not in cache:cache[key]=owner(box,gg[int(f)])
     return cache[key]
    snapshots={m:{} for m in models};exports={m:[] for m in models};ts={}
    def observer(method):
     def observe(f,stage,pool,indices,pf,qf,mask,prior,allowed,gallery):
      vals={};rewards={};pairs={}
      with torch.no_grad():
       for name,m in models.items():
        pp,qq,dd=m(torch.from_numpy(pf),torch.from_numpy(qf),True);reward=prior.copy();reward[mask]+=(pp.numpy()-qq.numpy()[:,None])[mask];rewards[name]=reward;pairs[name]=dict(assign(reward,allowed));vals[name]=dd
      for i,t in enumerate(pool):
       recent=[own(ff,b) for ff,b,_ in t.history[-2:]];when=gallery[t.id][2] if t.id in gallery else None;gh=next((h for h in t.history if h[0]==when),None) if when is not None else None;go=own(when,gh[1]) if gh is not None else None;src=recent[0] if len(recent)==2 and recent[0] is not None and recent[0]==recent[1]==go else None;prev=hits.get((f'{method}_s{seed}',seq,t.last_seen,t.id));bd=indices[pairs[OLD][i]] if i in pairs[OLD] else None;nd=indices[pairs[NEW][i]] if i in pairs[NEW] else None;edges=[]
       context=dict(seed=seed,sequence=seq,method=method,frame=f,original_frame=f+offset,stage=stage,track_id=t.id,gap=f-t.last_seen-1,source_GT=src,last_GT=recent[-1],gallery_GT=go,last_native_GT=int(prev['gt_id']) if prev else None,source_last_frame=t.last_seen,old_det=bd,new_det=nd,same_state_assignment_changed=bd!=nd)
       for j in np.flatnonzero(allowed[i]):
        k=indices[j];learned=bool(mask[i,j]);edge=dict(det_index=k,target_GT=own(f,d[k,:4]),det_box=d[k,:4].tolist(),learned_edge=learned,old_reward=float(rewards[OLD][i,j]),new_reward=float(rewards[NEW][i,j]),pair_features=pf[i,j].tolist(),query_features=qf[i].tolist(),column_rivals=int(allowed[:,j].sum()),row_candidates=int(allowed[i].sum()))
        for name,tag in [(OLD,'old'),(NEW,'new')]:
         for feature in ['alpha','motion','appearance','delta']:edge[tag+'_'+feature]=float(vals[name][feature][i,j]) if learned else None
         edge[tag+'_no_match_delta']=float(vals[name]['no_match_delta'][i]) if learned else None
        edge['score_change']=edge['new_reward']-edge['old_reward'];edges.append(edge);snapshots[method][(stage,t.id,k)]=dict(**context,**edge)
       if bd!=nd:qh.write(json.dumps(dict(**context,edges=edges))+'\n')
     return observe
    for method,m in models.items():ts[method]=T(info['fps'],'Learned',scorer(m),observer=observer(method),max_low_gap=4,gate_mode='baseline')
    first=None
    for f in range(1,info['validation_frames']+1):
     lo,hi=z['offsets'][f-1:f+1];d=np.asarray(z['boxes'][lo:hi],float);v=z['reid'][lo:hi];current={}
     for method,t in ts.items():
      snapshots[method].clear();start=len(t.events);out=t.update(d,v);current[method]=np.asarray(out,float);exports[method].extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in out])
      for ev in t.events[start:]:
       if ev['stage']=='birth':continue
       hit=hits.get((f'{method}_s{seed}',seq,f,ev['track_id']));ss=snapshots[method].get((ev['stage'],ev['track_id'],ev['det_index']),{});row=dict(seed=seed,sequence=seq,method=method,frame=f,original_frame=f+offset,track_id=ev['track_id'],stage=ev['stage'],gap=ev.get('elapsed',1)-1,det_index=ev['det_index'],IoU=ev['IoU'],native_GT=int(hit['gt_id']) if hit else None,native_IDSW=bool(hit and hit['IDSW']=='True'))
       for key in ['source_GT','last_GT','gallery_GT','last_native_GT','source_last_frame','target_GT','old_det','new_det','same_state_assignment_changed','old_reward','new_reward','score_change','column_rivals','row_candidates']+[f'{tag}_{feature}' for tag in ['old','new'] for feature in ['alpha','motion','appearance','delta','no_match_delta']]:row[key]=ss.get(key)
       row['strict_identity']='uncertain' if row['source_GT'] is None or row['target_GT'] is None else 'same_person' if row['source_GT']==row['target_GT'] else 'wrong_person'
       if ew is None:ew=csv.DictWriter(eh,fieldnames=list(row));ew.writeheader()
       ew.writerow(row)
     a,b=current.values()
     if first is None and (a.shape!=b.shape or a.tobytes()!=b.tobytes()):first=f
    for method in models:
     path=root/'MOT17/trackers'/f'{method}_s{seed}'/'data'/f'{seq}.txt';archive=np.loadtxt(path,delimiter=',',ndmin=2);out=np.asarray(exports[method]);assert archive.shape==out.shape and archive.tobytes()==out.tobytes();checks.append(dict(seed=seed,sequence=seq,method=method,frames=info['validation_frames'],archive_exact=True))
    firsts.append(dict(seed=seed,sequence=seq,first_output_divergence=first,original_frame=first+offset if first else None));print('TRACE',seed,seq,first,flush=True)
 c.save(OUT/'trace_checks.json',checks);c.save(OUT/'first_divergences.json',firsts);c.save(OUT/'feature_names.json',dict(pair=PAIR_NAMES,query=QUERY_NAMES));c.verify();print('TRACE COMPLETE',flush=True)
if __name__=='__main__':main()
