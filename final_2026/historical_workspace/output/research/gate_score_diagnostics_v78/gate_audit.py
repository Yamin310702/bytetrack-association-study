"""Descriptive GT labels are attached after GT-free tracking decisions; no interventions."""
import boot as b
import torch,numpy as np,json,gzip,csv,collections
from fusion import load,scorer
from model import load as load_recovery,choose
from proposals import propose
from assignment import iou_matrix
def visibility_returns(gt):
 out={}
 for gid in np.unique(gt[:,1]).astype(int):
  rr=gt[(gt[:,1]==gid)&(gt[:,6]!=0)&(gt[:,7]==1)];last=None;run=0
  for r in rr:
   f=int(r[0]);v=float(r[8])
   if last is None or f!=last+1:run=0
   if v>=.5 and run>0:out[(f,gid)]=run
   run=run+1 if 0<=v<.5 else 0;last=f
 return out
def main():
 p=b.verify();torch.set_num_threads(1);T=b.module('v78_trace_tracker',b.HERE/'trace_tracker.py').Tracker;owner=b.module('v78_owner',b.ROOT/'recovery_failure_audit_v43/labels.py').owner;entries=[];checks=[];stats=collections.Counter();edges=[];returns=[]
 for e in p['full_inputs']:
  for seed in p['seeds']:
   ce=next(r for r in p['cached_E4'] if r['seed']==seed and r['sequence']==e['sequence']);entries.append({**e,'seed':seed,'cache':ce['path'],'cache_sha256':ce['sha256'],'phase':'selection04_05_11','measure_first':p['train_boundaries'][e['sequence']]+1})
 for e in p['inputs']:entries.append({**e,'phase':'comparison09_13','measure_first':1})
 for e in entries:
  seq=e['sequence'];seed=e['seed'];info=e['info'];first=info['first_original_frame'];frames=info['validation_frames'];assert b.sha(e['cache'])==e['cache_sha256']
  with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
  base,_=load(next(r['path'] for r in p['models'] if r['seed']==seed));fn=scorer(base);teacher,_=load_recovery(b.c.OUT/'models'/f's{seed}'/'best.pt');t=T(info['fps'],'Learned',fn,max_low_gap=4,gate_mode='baseline');registry={};gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);gg={f:gt[gt[:,0]==f+first-1] for f in range(1,frames+1)};vis_returns=visibility_returns(gt);observed=[];local=[];late={};path=b.OUT/'records'/f'{seq}_s{seed}.csv.gz';path.parent.mkdir(parents=True,exist_ok=True)
  def late_probe(tt,pred,d,v,ut,ud,out):
   rr=propose(tt,pred,d,v,ut,ud,out,fn);late.clear();late.update(proposals={(r['track_id'],r['det_index']) for r in rr},selected=set(choose(teacher,rr,anti=True)));return []
  t.late_policy=late_probe
  with gzip.open(path,'wt',newline='') as handle:
   writer=None
   for f in range(1,frames+1):
    lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];vec=z['reid'][lo:hi];g=gg[f];valid=(g[:,6]!=0)&(g[:,7]==1);g=g[valid];gb=g[:,2:6].copy();gb[:,2:]+=gb[:,:2];own=[owner(box[:4],gg[f]) for box in d];ov=iou_matrix(gb,d[:,:4]);anchored=collections.defaultdict(list)
    for tid,m in registry.items():
     if m['anchor'] is not None:anchored[m['anchor']].append(m)
    before={};alive={tr.id for tr in t.tracks}
    for row in g:
     gid=int(row[1]);group=anchored.get(gid,[])
     if not group:before[gid]=None;continue
     last=max(m['track'].last_seen for m in group);best=[m for m in group if m['track'].last_seen==last]
     if len(best)!=1:before[gid]=dict(tie=True);continue
     m=best[0];tr=m['track'];gap=f-tr.last_seen-1;recent=m['owners'][-2:];clean=len(recent)==2 and all(x==gid for x in recent) and m['gallery_owner']==gid;before[gid]=dict(tie=False,id=tr.id,gap=gap,clean=clean,confirmed=tr.confirmed,live=tr.id in alive and gap<=(t.config.max_missed if tr.confirmed else 0))
    start=len(t.events);out=t.update(d,vec);events=t.events[start:];observed.extend([[ff,tid,x,y,x2-x,y2-y,score,-1,-1,-1] for ff,tid,x,y,x2,y2,score in out]);selected={r['track_id']:r for r in events if r['stage']!='birth'}
    if f>=e['measure_first']:
     for i,row in enumerate(g):
      gid=int(row[1]);s=before[gid];support=[int(k) for k in np.flatnonzero((ov[i]>=.5)&(d[:,4]>=.1))];clean=[k for k in support if own[k]==gid];gap=s.get('gap') if s and not s.get('tie') else None;tid=s.get('id') if s and not s.get('tie') else None;occ=vis_returns.get((f+first-1,gid));record=dict(phase=e['phase'],seed=seed,sequence=seq,frame=f,original_frame=f+first-1,GT=gid,visibility=float(row[8]),visibility_return_gap=occ,observation_gap=gap,gap_seconds=gap/info['fps'] if gap is not None else None,gap_bucket=b.gap_bucket(gap),source_track=tid,source_clean=bool(s and not s.get('tie') and s['clean']),source_live=bool(s and not s.get('tie') and s['live']),source_confirmed=bool(s and not s.get('tie') and s['confirmed']),geometric_boxes=len(support),clean_boxes=len(clean),gate_denominator=False,IoU_gate_blocked=False,eligible_edges=0,passing_edges=0,actual_stage_allowed_edges=0,late_proposal_edges=0,late_teacher_selected_edges=0,category='')
      eligible=[];passing=[]
      if not support:category='no_cached_geometric_box'
      elif not clean:category='ambiguous_cached_boxes_only'
      elif not s:category='no_prior_source_anchor'
      elif s.get('tie'):category='tied_latest_source_tracks'
      elif not s['clean']:category='source_uncertain_or_drifted'
      elif not s['live']:category='source_expired_or_absent'
      elif not s['confirmed']:category='source_unconfirmed'
      else:
       predicted=t.trace_predictions[tid];predov=iou_matrix([predicted],d[:,:4])[0]
       for k in clean:
        eligible_edge=bool(d[k,4]>=.6 or(.1<=d[k,4]<.6 and gap<=4));minimum=.3 if d[k,4]>=.6 else .5
        if eligible_edge:
         eligible.append(k)
         if predov[k]>=minimum:passing.append(k)
         edge=dict(phase=e['phase'],seed=seed,sequence=seq,frame=f,original_frame=f+first-1,GT=gid,source_track=tid,gap=gap,gap_bucket=b.gap_bucket(gap),score=float(d[k,4]),stage='high' if d[k,4]>=.6 else 'low' if gap==0 else 'recovery',predicted_IoU=float(predov[k]),minimum=minimum,IoU_blocked=bool(predov[k]<minimum));edges.append(edge)
       record.update(gate_denominator=bool(eligible),IoU_gate_blocked=bool(eligible and not passing),eligible_edges=len(eligible),passing_edges=len(passing),late_proposal_edges=sum((tid,k) in late['proposals'] for k in clean),late_teacher_selected_edges=sum((tid,k) in late['selected'] for k in clean))
       for stage in t.trace_stages:
        if tid not in stage['pool'] or not stage.get('indices'):continue
        si=stage['pool'].index(tid)
        for k in clean:
         if k in stage['indices'] and stage['allowed'][si,stage['indices'].index(k)]:record['actual_stage_allowed_edges']+=1
       ev=selected.get(tid);correct=bool(ev and own[ev['det_index']]==gid)
       category='score_or_gap_scope_excluded' if not eligible else 'all_correct_pairs_fail_IoU' if not passing else 'correct_source_match' if correct else 'IoU_passed_but_not_assigned_or_consumed'
      record['category']=category;local.append(record);stats[(e['phase'],category)]+=1
      if occ is not None:returns.append(record.copy())
      if writer is None:writer=csv.DictWriter(handle,fieldnames=list(record));writer.writeheader()
      writer.writerow(record)
    tracks={tr.id:tr for tr in t.tracks}
    for ev in events:
     tid,k=ev['track_id'],ev['det_index'];tr=tracks.get(tid)
     if tr is None:continue
     m=registry.setdefault(tid,dict(track=tr,anchor=None,owners=[],owner_frames=[],gallery_owner=None));m['track']=tr;m['owners']=(m['owners']+[own[k]])[-2:];m['owner_frames']=(m['owner_frames']+[f])[-2:]
     if m['anchor'] is None and len(m['owners'])==2 and m['owners'][0] is not None and m['owners'][0]==m['owners'][1] and m['owner_frames'][1]==m['owner_frames'][0]+1:m['anchor']=own[k]
     if ev['stage'] in ['birth','high','confirmation'] and np.linalg.norm(vec[k])>0:m['gallery_owner']=own[k]
    t.events=[]
   actual=np.asarray(observed)
   if e['phase']=='comparison09_13':
    ref=np.loadtxt(b.V74/'results/tracking/validation_development_half/MOT17/trackers'/f'V71_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);assert actual.shape==ref.shape and actual.tobytes()==ref.tobytes()
   else:
    for phase,a,bb in [('train',1,p['train_boundaries'][seq]),('selection',p['train_boundaries'][seq]+1,frames)]:
     part=actual[(actual[:,0]>=a)&(actual[:,0]<=bb)].copy();part[:,0]-=a-1;ref=np.loadtxt(b.ROOT/'learned_safe_recovery_v73/results/label_tracking'/phase/'MOT17/trackers'/f'baseline_s{seed}'/'data'/f'{seq}.txt',delimiter=',',ndmin=2);assert part.shape==ref.shape and part.tobytes()==ref.tobytes()
  b.save(b.OUT/'runs'/f'{seq}_s{seed}.json',dict(phase=e['phase'],seed=seed,sequence=seq,records=local));checks.append(dict(phase=e['phase'],seed=seed,sequence=seq,processed_frames=frames,measured_GT_observations=len(local),archive_exact=True,late_probe_applies_no_updates=True));print('AUDIT',checks[-1],flush=True)
 b.write(b.OUT/'eligible_gate_edges.csv',edges);b.write(b.OUT/'visibility_return_episodes.csv',returns);b.save(b.OUT/'gate_checks.json',checks);b.save(b.OUT/'category_counts.json',[dict(phase=k[0],category=k[1],count=v) for k,v in stats.items()]);b.verify()
if __name__=='__main__':main()
