import common as c
import argparse,copy,collections,csv,gzip,json,hashlib,importlib.util,time
import numpy as np
from logic import iou,align,gap_bucket,eligible,classify

def array_hash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def tensor_hash(m):return hashlib.sha256(b''.join(k.encode()+v.detach().cpu().numpy().tobytes() for k,v in sorted(m.state_dict().items()))).hexdigest()
def load_owner():
 spec=importlib.util.spec_from_file_location('audit_only_conservative_owner',c.ROOT/'recovery_failure_audit_v43/labels.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module.owner

def collect_baseline(Tracker,fps,predict,z,v,frames):
 t=Tracker(fps,'Learned',predict,max_low_gap=4);observations=[];numeric=[]
 for f in range(1,frames+1):
  lo,hi=z['offsets'][f-1:f+1];before=len(t.events);out=t.update(z['boxes'][lo:hi],v[lo:hi]);indices={e['track_id']:e['det_index'] for e in t.events[before:]}
  for row in out:
   ff,tid,x,y,x2,y2,score=row;observations.append([int(ff),int(tid),int(indices[tid])]);numeric.append([ff,tid,x,y,x2-x,y2-y,score,-1,-1,-1])
 return np.asarray(observations,np.int64).reshape(-1,3),np.asarray(numeric,np.float64).reshape(-1,10)

def main(scene,seed):
 p=c.verify();c.setup();import torch
 from gap_tracker import Tracker
 from network import load,scorer
 from matching_geometry import hold_observed_size
 from kalman import measurement
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 e=next(x for x in p['inputs'] if x['sequence']==scene);modelinfo=next(x for x in p['models'] if x['seed']==seed);m,_=load(modelinfo['path']);before_model=tensor_hash(m);predict=scorer(m);started=time.time()
 with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
 with np.load(e['features']) as zz:v=zz['reid'].copy()
 frames=e['info']['validation_frames'];fps=e['info']['fps'];first=e['info']['first_original_frame'];assert len(z['offsets'])==frames+1 and len(v)==len(z['boxes'])
 print('BASELINE',scene,seed,frames,flush=True);base_obs,base_numeric=collect_baseline(Tracker,fps,predict,z,v,frames)
 if e['reference_kind']=='archive_observations':
  ref=c.ROOT/'recovery_failure_audit_v43/results/archive'/scene/f'V31_s{seed}.npz';meta=json.loads(ref.with_suffix('.json').read_text());assert c.sha(ref)==meta['sha256'];arch=np.load(ref)['observations'];assert base_obs.shape==arch.shape and base_obs.tobytes()==arch.tobytes(),'Archived observation mismatch'
  reference_kind='frame/track/detection-index exact; boxes/scores are fixed cache lookups'
 else:
  ref=c.ROOT/'gap_matching_ablation_v37/results/tracking/validation/MOT17/trackers'/f'g04_V31_s{seed}'/'data'/f'{scene}.txt';arch=np.loadtxt(ref,delimiter=',',ndmin=2);assert base_numeric.shape==arch.shape and base_numeric.tobytes()==arch.tobytes(),'Archived numeric mismatch';reference_kind='all ten numeric output columns byte exact'
 print('REFERENCE_EXACT',scene,seed,flush=True)
 gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);by_orig={int(f):gt[gt[:,0]==f] for f in np.unique(gt[:,0])};owner=load_owner();owner_frames={};gt_frames={}
 for f in range(1,frames+1):
  g=by_orig.get(first+f-1,np.empty((0,9)));gt_frames[f]=g;lo,hi=z['offsets'][f-1:f+1];owner_frames[f]=[owner(box[:4],g) for box in z['boxes'][lo:hi]]
 traces=[]
 def observe(frame,stage,pool,indices,pf,qf,mask,prior,allowed,gallery):
  # All captured inputs are GT-free tracker/scorer values. Offline labels are read only after update returns.
  traces.append(dict(stage=stage,track_ids=[a.id for a in pool],indices=np.asarray(indices,int),mask=mask.copy(),allowed=allowed.copy(),prior=prior.copy(),pair=None,no=None))
 def capture_score(pf,qf):
  dp,dq=predict(pf,qf);r=traces[-1];r['pair']=dp.copy();r['no']=dq.copy();return dp,dq
 t=Tracker(fps,'Learned',capture_score,observer=observe,max_low_gap=4);registry={};counts=collections.Counter();buckets={};cases=[];gate_edges=[];obs=[];numeric=[];pred_checks=0;gt_observations=0
 path=c.OUT/'records'/f'{scene}_s{seed}.csv.gz';path.parent.mkdir(parents=True,exist_ok=True);writer=None;handle=gzip.open(path,'wt',newline='');examples_per_category=collections.Counter()
 for f in range(1,frames+1):
  g_all=gt_frames[f];valid=(g_all[:,6]!=0)&(g_all[:,7]==1);g=g_all[valid];gboxes=g[:,2:6].copy();gboxes[:,2:]+=gboxes[:,:2];lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];vec=v[lo:hi];owners=owner_frames[f];ov_gt=iou(gboxes,d[:,:4]);live_ids={a.id for a in t.tracks};by_anchor=collections.defaultdict(list)
  for tid,meta in registry.items():
   if meta['anchor'] is not None:by_anchor[meta['anchor']].append(meta)
  pre={}
  for row in g:
   gid=int(row[1]);group=by_anchor.get(gid,[])
   if not group:pre[gid]=None;continue
   latest=max(a['track'].last_seen for a in group);rr=[a for a in group if a['track'].last_seen==latest]
   if len(rr)!=1:pre[gid]=dict(tie=True);continue
   a=rr[0];tr=a['track'];missing=f-tr.last_seen-1;assert missing>=0
   live=tr.id in live_ids and missing<=t.config.max_missed
   recent=a['observations'][-2:];clean=len(recent)==2 and all(x['owner']==gid for x in recent) and a['gallery_owner']==gid
   snap=dict(tie=False,id=tr.id,last_seen=tr.last_seen,missing=missing,live=live,confirmed=tr.confirmed,clean=clean,state=tr.state,recent=copy.deepcopy(recent),gallery_owner=a['gallery_owner'],gallery_frame=a['gallery_frame'],gallery_vector=t.gallery[tr.id][0].copy() if tr.id in t.gallery else None,last_box=tr.box.copy())
   if live:
    before=tr.filter.x.tobytes()+tr.filter.P.tobytes();kf=copy.deepcopy(tr.filter);pb=kf.predict()
    if tr.confirmed and tr.state=='lost':pb=hold_observed_size(pb,tr.box)
    assert before==tr.filter.x.tobytes()+tr.filter.P.tobytes();pred_checks+=1
    snap.update(prediction=pb,P=kf.P.copy(),mean=kf.H@kf.x,S=kf.H@kf.P@kf.H.T+kf.R)
   pre[gid]=snap
  traces.clear();event_start=len(t.events);out=t.update(d,vec);events=t.events[event_start:];chosen={a['track_id']:a for a in events if a['stage']!='birth'};by_det={a['det_index']:a for a in events};out_ids={int(r[1]) for r in out};idxmap={a['track_id']:a['det_index'] for a in events}
  for row in out:
   ff,tid,x,y,x2,y2,score=row;obs.append([int(ff),int(tid),int(idxmap[tid])]);numeric.append([ff,tid,x,y,x2-x,y2-y,score,-1,-1,-1])
  aligned=align(gboxes,np.asarray([r[2:6] for r in out],float).reshape(-1,4))
  trace_by_id=collections.defaultdict(list)
  for r in traces:
   assert r['pair'] is not None and r['no'] is not None
   reward=r['prior'].copy();reward[r['mask']]+=(r['pair']-r['no'][:,None])[r['mask']]
   for ii,tid in enumerate(r['track_ids']):trace_by_id[tid].append(dict(stage=r['stage'],indices=r['indices'],allowed=r['allowed'][ii],mask=r['mask'][ii],prior=r['prior'][ii],pair=r['pair'][ii],no=float(r['no'][ii]),reward=reward[ii]))
  for gi,row in enumerate(g):
   gid=int(row[1]);s=pre[gid];source=None if not s or s.get('tie') else s['id'];ev=chosen.get(source);selected=ev['det_index'] if ev else None;selected_owner=owners[selected] if selected is not None else None
   support=np.flatnonzero(ov_gt[gi]>=.5).tolist();clean_support=[k for k in support if owners[k]==gid];correct=bool(s and not s.get('tie') and s['clean'] and ev and selected_owner==gid and source in out_ids)
   missing=s['missing'] if source else None;aa=aligned.get(gi);aligned_id=int(out[aa][1]) if aa is not None else None
   q=dict(phase=e['phase'],sequence=scene,seed=seed,local_frame=f,original_frame=first+f-1,gt_id=gid,visibility=float(row[8]),visibility_bucket='low_lt_0.5' if row[8]>=0 and row[8]<.5 else 'visible_ge_0.5' if row[8]>=.5 else 'unknown',output_aligned=aa is not None,aligned_track=aligned_id,source_track=source,source_tie=bool(s and s.get('tie')),source_clean=bool(source and s['clean']),source_live=bool(source and s['live']),source_confirmed=bool(source and s['confirmed']),source_last_seen=s['last_seen'] if source else None,missing_frames=missing,missing_seconds=missing/fps if missing is not None else None,model_elapsed_seconds=(missing+1)/fps if missing is not None else None,gap_bucket=gap_bucket(missing),cached_support_count=len(support),clean_support_count=len(clean_support),eligible_candidate_count=0,gate_passing_count=0,actual_target_edges=0,feature_valid_target_edges=0,max_target_predicted_iou=None,max_target_cosine=None,min_target_mahalanobis4=None,min_target_mahalanobis2=None,max_actual_target_reward=None,source_selected_det=selected,source_selected_owner=selected_owner,source_selected_stage=ev['stage'] if ev else None,selected_reward=None,target_consumed=False,correct_source_output=correct,gate_denominator=False,gate_pass_potential=False,category='',detail='')
   peredge=[];actual=[];selected_stage_row=None
   if source and s['live'] and clean_support:
    predov=iou([s['prediction']],d[:,:4])[0];q['max_target_predicted_iou']=max(float(predov[k]) for k in clean_support)
    cos=vec@s['gallery_vector'] if s['gallery_vector'] is not None else None
    if cos is not None:q['max_target_cosine']=max(float(cos[k]) for k in clean_support)
    for k in clean_support:
     iseligible=eligible(float(d[k,4]),missing,s['confirmed'],s['live']);minimum=.3 if d[k,4]>=.6 else .5;passes=iseligible and predov[k]>=minimum
     residual=measurement(d[k,:4])-s['mean'];dm4=float(residual@np.linalg.solve(s['S'],residual));dm2=float(residual[:2]@np.linalg.solve(s['S'][:2,:2],residual[:2]));assert dm4>=-1e-8 and dm2>=-1e-8
     peredge.append(dict(det_index=k,score=float(d[k,4]),predicted_iou=float(predov[k]),minimum_iou=minimum,score_gap_eligible=iseligible,passes_gate=bool(passes),cosine=float(cos[k]) if cos is not None else None,mahalanobis4=dm4,mahalanobis2=dm2))
    q['eligible_candidate_count']=sum(x['score_gap_eligible'] for x in peredge);q['gate_passing_count']=sum(x['passes_gate'] for x in peredge);q['min_target_mahalanobis4']=min(x['mahalanobis4'] for x in peredge);q['min_target_mahalanobis2']=min(x['mahalanobis2'] for x in peredge)
    for tr in trace_by_id[source]:
     if ev and tr['stage']==ev['stage']:selected_stage_row=tr
     for j,k in enumerate(tr['indices']):
      if k in clean_support and tr['allowed'][j]:actual.append(dict(stage=tr['stage'],det_index=int(k),model_mask=bool(tr['mask'][j]),reward=float(tr['reward'][j]),prior=float(tr['prior'][j]),pair=float(tr['pair'][j]),no_match=tr['no']))
    q['actual_target_edges']=len(actual);q['feature_valid_target_edges']=sum(x['model_mask'] for x in actual);q['max_actual_target_reward']=max((x['reward'] for x in actual),default=None);q['target_consumed']=any(k in by_det and by_det[k]['track_id']!=source for k in clean_support)
    if selected_stage_row is not None:
     jj=np.flatnonzero(selected_stage_row['indices']==selected)
     if len(jj):q['selected_reward']=float(selected_stage_row['reward'][jj[0]])
   q['gate_denominator']=bool(q['source_clean'] and q['source_live'] and q['source_confirmed'] and q['clean_support_count'] and q['eligible_candidate_count']);q['gate_pass_potential']=bool(q['gate_denominator'] and q['gate_passing_count']);q['category']=classify(q)
   q['detail']='Geometric identity proxy; not official FN or unique causal attribution'
   if correct and aligned_id!=source:q['detail']='Source correctly owns target but diagnostic alignment chose another output'
   if q['source_clean'] and q['gate_denominator'] and not q['gate_passing_count']:assert q['category']=='iou_gate_excludes_clean_target'
   if writer is None:writer=csv.DictWriter(handle,fieldnames=list(q));writer.writeheader()
   writer.writerow(q);gt_observations+=1;counts[q['category']]+=1
   for bucket_kind,bucket in [('gap',q['gap_bucket']),('visibility',q['visibility_bucket'])]:
    key=(bucket_kind,bucket);bb=buckets.setdefault(key,collections.Counter());bb['gt_observations']+=1;bb['gate_denominator']+=int(q['gate_denominator']);bb['gate_pass']+=int(q['gate_pass_potential']);bb['correct_source_output']+=int(correct);bb[q['category']]+=1
   if q['category']=='iou_gate_excludes_clean_target':
    for ee in peredge:gate_edges.append({**{k:q[k] for k in ['phase','sequence','seed','local_frame','original_frame','gt_id','source_track','missing_frames','missing_seconds','visibility']},**ee})
   # Keep compact representative case metadata; no intervention or training examples are produced.
   if source and s['live'] and q['category'] not in ['correct_source_match','no_cached_box_iou05'] and examples_per_category[q['category']]<40:
    cases.append(dict(record=q.copy(),GT_box=gboxes[gi].tolist(),predicted_box=s['prediction'].tolist(),source_last_box=s['last_box'].tolist(),source_recent=s['recent'],edges=peredge,actual_edges=actual,target_boxes=[dict(index=k,box=d[k,:4].tolist()) for k in clean_support],selected_box=d[selected,:4].tolist() if selected is not None else None));examples_per_category[q['category']]+=1
  # Update offline identity metadata strictly after this frame's tracker decisions and audit.
  all_tracks={tr.id:tr for tr in t.tracks}
  for ev in events:
   tid,k=ev['track_id'],ev['det_index'];tr=all_tracks.get(tid)
   if tr is None:continue
   meta=registry.setdefault(tid,dict(track=tr,anchor=None,observations=[],gallery_owner=None,gallery_frame=None));meta['track']=tr;meta['observations'].append(dict(frame=f,original_frame=first+f-1,owner=owners[k],box=d[k,:4].tolist(),det_index=int(k)));meta['observations']=meta['observations'][-2:]
   if meta['anchor'] is None and len(meta['observations'])==2:
    a,b=meta['observations']
    if b['frame']==a['frame']+1 and a['owner'] is not None and a['owner']==b['owner']:meta['anchor']=a['owner']
   if ev['stage'] in ['birth','high','confirmation'] and np.linalg.norm(vec[k])>0:meta['gallery_owner']=owners[k];meta['gallery_frame']=f
  if f%250==0:print('AUDIT',scene,seed,f,'/',frames,'GT observations',gt_observations,flush=True)
 handle.close();observed=np.asarray(obs,np.int64).reshape(-1,3);outnum=np.asarray(numeric,np.float64).reshape(-1,10)
 assert base_obs.shape==observed.shape and base_obs.tobytes()==observed.tobytes(),'Observer changed observation outputs';assert base_numeric.shape==outnum.shape and base_numeric.tobytes()==outnum.tobytes(),'Observer changed numeric output';assert tensor_hash(m)==before_model,'Model changed'
 prefix=f'{scene}_s{seed}';c.save(c.OUT/'cases'/f'{prefix}.json',cases);c.write(c.OUT/'gate_edges'/f'{prefix}.csv',gate_edges)
 sums=dict(sequence=scene,phase=e['phase'],seed=seed,frames=frames,first_original_frame=first,gt_observations=gt_observations,categories=dict(counts),buckets=[dict(kind=k[0],bucket=k[1],**dict(v)) for k,v in buckets.items()],gate_denominator=sum(v['gate_denominator'] for (kind,b),v in buckets.items() if kind=='gap'),gate_pass=sum(v['gate_pass'] for (kind,b),v in buckets.items() if kind=='gap'))
 c.save(c.OUT/'runs'/f'{prefix}.json',sums);c.save(c.OUT/'checks'/f'{prefix}.json',dict(complete=True,sequence=scene,seed=seed,GT_used_in_tracker=False,GT_used_in_scorer=False,observer_observations_byte_exact=True,observer_numeric_outputs_byte_exact=True,archived_reference_exact=True,reference_kind=reference_kind,reference_path=str(ref),reference_sha256=c.sha(ref),baseline_numeric_sha256=array_hash(base_numeric),observed_numeric_sha256=array_hash(outnum),model_tensor_unchanged=True,nonmutating_prediction_checks=pred_checks,record_sha256=c.sha(path),records=gt_observations,frames=frames,seconds=time.time()-started));c.verify()
 print('COMPLETE',scene,seed,dict(counts),'seconds',round(time.time()-started,2),flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--scene',required=True);a.add_argument('--seed',type=int,required=True);args=a.parse_args();main(args.scene,args.seed)
