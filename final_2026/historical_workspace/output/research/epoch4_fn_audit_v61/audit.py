import common as c
import torch,numpy as np,json,csv,gzip,collections
from network import load,scorer
from assignment import iou_matrix
from trace_tracker import Tracker
from classify import route,detection_disposition
def main():
 p=c.prepare();torch.set_num_threads(1);original=c.module('v61_original_tracker',c.ROOT/'selective_gap_gate_v48/tracker.py').Tracker;owner=c.module('v61_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;checks=[];small=[];casepath=c.OUT/'cases.jsonl.gz';casepath.parent.mkdir(parents=True,exist_ok=True)
 with gzip.open(casepath,'wt') as dest:
  for e in p['inputs']:
   seed=e['seed'];scene=e['sequence'];info=e['info'];m,_=load(next(r['path'] for r in p['rank_models'] if r['seed']==seed));before_weights={k:v.clone() for k,v in m.state_dict().items()};fn=scorer(m);t=Tracker(info['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');plain=original(info['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline')
   with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
   with np.load(e['weak_cache']) as zz:weakz={k:zz[k] for k in zz.files}
   with np.load(c.OUT/'native'/f's{seed}'/f'{scene}.npz') as zz:native={k:zz[k] for k in zz.files}
   assert str(native['bbox_format'])=='xyxy'
   gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);by={f:gt[gt[:,0]==info['first_original_frame']+f-1] for f in range(1,info['validation_frames']+1)};cache={};anchors={};retired=collections.defaultdict(list);exports=[];counts=collections.Counter()
   def own(f,b):
    key=(int(f),np.asarray(b,np.float64).tobytes())
    if key not in cache:cache[key]=owner(b,by[int(f)])
    return cache[key]
   def annotate(s):
    hist=s['history'];a=anchors.setdefault(s['id'],dict(processed=0,previous=None,anchor=None))
    for f,b,_ in hist[a['processed']:]:
     o=own(f,b)
     if a['anchor'] is None and o is not None and o==a['previous']:a['anchor']=o
     a['previous']=o
    a['processed']=len(hist);recent=[own(f,b) for f,b,_ in hist[-2:]];go=own(s['gallery_frame'],s['gallery_box']) if s['gallery_frame'] is not None else None;stable=recent[0] if len(recent)==2 and recent[0] is not None and recent[0]==recent[1]==go else None
    return dict(s,stable_owner=stable,pending_owner=recent[-1] if recent else None,anchor_owner=a['anchor'],recent_owners=recent,gallery_owner=go)
   for f in range(1,info['validation_frames']+1):
    lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi];start=len(t.events);out=np.asarray(t.update(d,v),float);ref=np.asarray(plain.update(d,v),float);assert out.shape==ref.shape and out.tobytes()==ref.tobytes();exports.extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in out]);events=t.events[start:];pre=[annotate(s) for s in t.trace_before];live=[s for s in pre if s['id'] in t.trace_retained]
    for s in pre:
     if s['id'] not in t.trace_retained:
      oid=s['stable_owner'] if s['confirmed'] else s['pending_owner']
      if oid is not None:retired[oid].append(dict(track_id=s['id'],last_seen=s['last_seen'],expired_frame=f,confirmed=s['confirmed']))
    a,b=native['gt_offsets'][f-1:f+1];miss=native['FN_mask'][a:b];gids=native['gt_ids'][a:b][miss];gboxes=native['gt_boxes'][a:b][miss]
    if not len(gids):continue
    owners=[own(f,bb[:4]) for bb in d];overlap=iou_matrix(gboxes,d[:,:4]);wa,wb=weakz['offsets'][f-1:f+1];wd=weakz['boxes'][wa:wb];wd=wd[wd[:,4]<.10];wowners=[own(f,bb[:4]) for bb in wd];outputids=set(int(r[1]) for r in out);tra,trb=native['tracker_offsets'][f-1:f+1];nativeids=set(int(x) for x in native['tracker_ids'][tra:trb])
    for gi,(gid,gb) in enumerate(zip(gids,gboxes)):
     gid=int(gid);geom=np.flatnonzero(overlap[gi]>=.5).tolist();clean=[k for k in geom if owners[k]==gid];weakclean=[k for k,o in enumerate(wowners) if o==gid];case=dict(seed=seed,sequence=scene,frame=f,original_frame=info['first_original_frame']+f-1,gt_id=gid,GT_box=gb.tolist(),GT_visibility=float(next(r[8] for r in by[f] if int(r[1])==gid)),geometric_boxes=len(geom),clean_boxes=len(clean),clean_weak_boxes=len(weakclean),weak_only_clean_support=bool(weakclean and not clean));routes=[]
     if not geom:coverage='no_normal_geometric_detection';primary=dict(category=coverage,rank=0)
     elif not clean:coverage='geometric_only_uncertain_crop';primary=dict(category=coverage,rank=0)
     else:
      coverage='clean_useful_detection_present';verified=[s for s in live if s['confirmed'] and s['stable_owner']==gid];tentative=[s for s in live if not s['confirmed'] and s['pending_owner']==gid];historic=[s for s in live if s['anchor_owner']==gid and s['stable_owner']!=gid];case.update(verified_live_sources=len(verified),tentative_sources=len(tentative),historical_uncertain_sources=len(historic),retired_sources=retired.get(gid,[]));dispositions=[dict(det_index=k,**detection_disposition(k,t.trace_stages,events,outputids)) for k in clean];priorities={'emitted_output':6,'birth_waiting_confirmation':5,'positive_edges_not_assigned':4,'all_allowed_edges_nonpositive':3,'all_eligible_rows_fail_IoU':2,'no_eligible_track_rows':1};case['detection_dispositions']=dispositions;case['box_disposition']=max(dispositions,key=lambda r:priorities[r['category']])['category']
      for k in clean:
       det=dict(det_index=int(k),det_box=d[k,:4].tolist(),det_score=float(d[k,4]),GT_IoU=float(overlap[gi,k]));ev=next((x for x in events if x['det_index']==k),None)
       if ev is not None and ev['track_id'] in outputids:routes.append(dict(det,category='emitted_but_native_FN',rank=100,track_id=ev['track_id'],stage=ev['stage'],native_output_survives=ev['track_id'] in nativeids))
       for s in verified+tentative:
        r=route(s,k,float(d[k,4]),f,t.trace_stages,events,t.trace_predictions);r.update(det,source_recent_owners=s['recent_owners'],source_gallery_owner=s['gallery_owner'],source_anchor_owner=s['anchor_owner']);chosen=r.get('selected_det_index');r['selected_detection_owner']=owners[chosen] if chosen is not None else None;routes.append(r)
       if not verified and not tentative:
        if retired.get(gid) and d[k,4]<.6:routes.append(dict(det,category='expired_source_low_score_no_birth',rank=45))
        elif historic:routes.append(dict(det,category='historical_source_uncertain',rank=35))
        if d[k,4]<.6:routes.append(dict(det,category='low_score_no_verified_source',rank=30))
       if ev is not None and ev['stage']=='birth' and ev['track_id'] not in outputids:routes.append(dict(det,category='new_track_waiting_confirmation',rank=40,track_id=ev['track_id'],stage='birth'))
       if ev is None and not routes:routes.append(dict(det,category='unresolved_unused_detection',rank=0))
      assert routes;primary=max(routes,key=lambda r:(r['rank'],r.get('GT_IoU',0),r.get('det_score',0),-r.get('det_index',0),-r.get('track_id',0)))
     case.update(coverage=coverage,category=primary['category'],primary=primary,route_categories=sorted({r['category'] for r in routes}),routes=routes);dest.write(json.dumps(case)+'\n');counts['FN']+=1;counts[coverage]+=1
     small.append({k:case[k] for k in ['seed','sequence','frame','original_frame','gt_id','GT_visibility','coverage','category','geometric_boxes','clean_boxes','clean_weak_boxes','weak_only_clean_support']})
    if f%100==0:print('AUDIT',seed,scene,f,dict(counts),flush=True)
   archived=np.loadtxt(e['reference_prediction'],delimiter=',',ndmin=2);actual=np.asarray(exports,float);assert actual.shape==archived.shape and actual.tobytes()==archived.tobytes();assert all(torch.equal(v,before_weights[k]) for k,v in m.state_dict().items());checks.append(dict(seed=seed,sequence=scene,frames=info['validation_frames'],FN=counts['FN'],trace_vs_original_byte_exact=True,archive_output_byte_exact=True,weights_unchanged=True,GT_not_used_by_decision_code=True));print('SEQUENCE COMPLETE',checks[-1],dict(counts),flush=True)
 assert len(small)==8159;c.write(c.OUT/'FN_cases.csv',small);c.save(c.OUT/'replay_checks.json',checks);print('ALL8159FN AUDITED',flush=True)
if __name__=='__main__':main()
