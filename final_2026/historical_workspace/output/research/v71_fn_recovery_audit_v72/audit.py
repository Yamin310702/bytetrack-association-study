from boot import c,OUT,METHOD
import torch,numpy as np,json,csv,gzip,collections
from fusion import load,scorer
from assignment import iou_matrix
from trace_tracker import Tracker
from classify import route,detection_disposition
def main():
 p=c.verify();torch.set_num_threads(1);T=c.module('v72_original',c.ROOT/'selective_gap_gate_v48/tracker.py').Tracker;owner=c.module('v72_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;checks=[];flat=[];candidates=[]
 with gzip.open(OUT/'all_FN_cases.jsonl.gz','wt') as h:
  for e in p['inputs']:
   seed=e['seed'];seq=e['sequence'];info=e['info'];m,_=load(c.OUT/'models'/METHOD/f's{seed}'/'best.pt');fn=scorer(m);t=Tracker(info['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');plain=T(info['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline')
   with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
   with np.load(OUT/'native'/f's{seed}'/f'{seq}.npz') as zz:native={k:zz[k] for k in zz.files}
   gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==info['first_original_frame']+f-1] for f in range(1,info['validation_frames']+1)};cache={};exports=[];nfn=0;localcand=0
   def own(f,b):
    key=(int(f),np.asarray(b,np.float64).tobytes())
    if key not in cache:cache[key]=owner(b,gg[int(f)])
    return cache[key]
   for f in range(1,info['validation_frames']+1):
    lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi];start=len(t.events);out=np.asarray(t.update(d,v),float);ref=np.asarray(plain.update(d,v),float);assert out.shape==ref.shape and out.tobytes()==ref.tobytes();exports.extend([[ff,tid,x,y,x2-x,y2-y,sc,-1,-1,-1] for ff,tid,x,y,x2,y2,sc in out]);events=t.events[start:];usedtracks={x['track_id'] for x in events if x['stage']!='birth'};useddets={x['det_index'] for x in events};pre=t.trace_before;outputs=set(int(r[1]) for r in out);owners=[own(f,b[:4]) for b in d]
    a,b=native['gt_offsets'][f-1:f+1];miss=native['FN_mask'][a:b];gids=native['gt_ids'][a:b][miss];gb=native['gt_boxes'][a:b][miss];ov=iou_matrix(gb,d[:,:4])
    annotated=[]
    for s in pre:
     recent=[own(ff,box) for ff,box,_ in s['history'][-2:]];go=own(s['gallery_frame'],s['gallery_box']) if s['gallery_frame'] is not None else None;strict=recent[0] if len(recent)==2 and recent[0] is not None and recent[0]==recent[1]==go else None;pending=recent[-1] if recent else None;annotated.append((s,strict,pending,go))
    for gi,(gid,box) in enumerate(zip(gids,gb)):
     gid=int(gid);geometric=np.flatnonzero(ov[gi]>=.5).tolist();clean=[k for k in geometric if owners[k]==gid];r=dict(seed=seed,sequence=seq,frame=f,original_frame=info['first_original_frame']+f-1,GT=gid,GT_box=box.tolist(),coverage='no_geometric_detection' if not geometric else 'geometric_but_ambiguous' if not clean else 'clean_useful_box',geometric_boxes=len(geometric),clean_boxes=len(clean),routes=[],late_recovery_candidates=[]);nfn+=1
     for k in clean:
      disp=detection_disposition(k,t.trace_stages,events,outputs);r.setdefault('dispositions',[]).append(dict(det_index=k,**disp))
      for s,strict,pending,go in annotated:
       confirmed=s['confirmed'];same=strict==gid if confirmed else pending==gid and go==gid and s['last_seen']==f-1
       if not same:continue
       tier='strict_confirmed' if confirmed else 'consistent_tentative';tid=s['id'];retained=tid in t.trace_retained
       if not retained:q=dict(category='expired_or_removed',rank=10,track_id=tid,det_index=k,source_confirmed=confirmed)
       else:q=route(s,k,float(d[k,4]),f,t.trace_stages,events,t.trace_predictions)
       q.update(source_tier=tier,source_last_frame=s['last_seen'],missing_gap=f-s['last_seen']-1,source_owner=strict if confirmed else pending,target_owner=owners[k],det_score=float(d[k,4]),det_GT_IoU=float(ov[gi,k]),det_box=d[k,:4].tolist());r['routes'].append(q)
       # Only an UNUSED detection and an UNMATCHED retained source can be added in a late stage.
       if retained and tid not in usedtracks and k not in useddets:
        case=dict(case=f'c{len(candidates):04d}',seed=seed,sequence=seq,frame=f,original_frame=r['original_frame'],GT=gid,track_id=tid,det_index=k,source_tier=tier,source_last_frame=s['last_seen'],missing_gap=q['missing_gap'],rejection=q['category'],det_score=float(d[k,4]),det_GT_IoU=float(ov[gi,k]),reward=q.get('reward'),track_detection_IoU=q.get('track_detection_IoU'),source_owner=q['source_owner'],target_owner=owners[k]);candidates.append(case);r['late_recovery_candidates'].append(case['case']);localcand+=1
     if clean:
      if r['routes']:r['primary_rejection']=max(r['routes'],key=lambda q:q['rank'])['category']
      else:r['primary_rejection']='no_strict_retained_or_tentative_source'
      if any(x['category']=='emitted_output' for x in r.get('dispositions',[])):r['primary_rejection']='useful_detection_already_emitted_native_FN'
     else:r['primary_rejection']=r['coverage']
     flat.append({k:r[k] for k in ['seed','sequence','frame','original_frame','GT','coverage','geometric_boxes','clean_boxes','primary_rejection']}|dict(late_candidate_pairs=len(r['late_recovery_candidates'])));h.write(json.dumps(r)+'\n')
   archive=np.loadtxt(c.OUT/'tracking/validation_development_half/MOT17/trackers'/f'{METHOD}_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);actual=np.asarray(exports);assert archive.shape==actual.shape and archive.tobytes()==actual.tobytes();checks.append(dict(seed=seed,sequence=seq,frames=info['validation_frames'],FN=nfn,late_candidate_pairs=localcand,trace_plain_archive_exact=True));print('AUDIT',checks[-1],flush=True)
 c.write(OUT/'FN_cases.csv',flat);c.save(OUT/'candidate_plan.json',dict(task='Every strict-source/consistent-tentative unused-clean-box late recovery pair, one at a time',GT_selected_diagnostic_only=True,no_training_or_policy_selection=True,cases=candidates));c.save(OUT/'audit_checks.json',checks);c.save(OUT/'coverage_summary.json',dict(total_FN=len(flat),coverage=dict(collections.Counter(r['coverage'] for r in flat)),primary_rejections=dict(collections.Counter(r['primary_rejection'] for r in flat if r['coverage']=='clean_useful_box')),candidate_pairs=len(candidates),candidate_FN_frames=len({(r['seed'],r['sequence'],r['frame'],r['GT']) for r in candidates})));c.verify();print('ALL FN AUDITED',len(flat),'CANDIDATES',len(candidates),flush=True)
if __name__=='__main__':main()
