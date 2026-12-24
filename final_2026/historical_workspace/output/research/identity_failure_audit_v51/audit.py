import common as c
import numpy as np,torch,json,csv,copy,collections,gzip
from logic import transitions,classify,origin
from tracker import Tracker
from gate import expand_gate
from assignment import iou_matrix
from matching_geometry import hold_observed_size
from model import load as fusion_load,scorer as fusion_scorer
from network import load as rank_load,scorer as rank_scorer

def main():
 p=c.prepare();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);owner=c.module('v51_conservative_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;all_events=[];all_rows=[];checks=[];details=[]
 for e in p['inputs']:
  scene=e['sequence'];first=e['info']['first_original_frame'];frames=e['info']['validation_frames'];zz=np.load(e['cache']);z={k:zz[k] for k in zz.files};zz.close();vectors=np.load(e['features'])['reid'];gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);gt_frames={};owner_frames={};lookup={}
  for f in range(1,frames+1):
   gg=gt[gt[:,0]==first+f-1];gt_frames[f]=gg;lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];owner_frames[f]=[owner(b[:4],gg) for b in d];lookup[f]={}
   for b,oid in zip(d[:,:4],owner_frames[f]):lookup[f].setdefault(np.asarray(b,np.float64).tobytes(),oid)
  def own(f,box):return lookup[f].get(np.asarray(box,np.float64).tobytes())
  for mi in p['methods']:
   with open(mi['matches']) as h:matches=[r for r in csv.DictReader(h) if r['sequence']==scene and r['variant']==mi['variant']]
   evs=transitions(matches);metric_rows=list(csv.DictReader(open(mi['metrics'])));expected=int(next(r['IDSW'] for r in metric_rows if r['sequence']==scene and r['variant']==mi['variant']));assert len(evs)==expected
   wanted=collections.defaultdict(list)
   for i,ev in enumerate(evs):
    ev.update(event_id=i,method=mi['name'],seed=mi['seed'],sequence=scene,original_frame=first+ev['frame']-1)
    for f in range(ev['previous_match_frame']+1,ev['frame']+1):wanted[f].append(ev)
   model,_=(fusion_load if mi['name']=='hard_replay' else rank_load)(mi['model']);predict=(fusion_scorer if mi['name']=='hard_replay' else rank_scorer)(model);initial={k:v.clone() for k,v in model.state_dict().items()};counter=None
   if mi['name']=='hard_replay':
    path=c.ROOT/'shared_yolov8_motion/rollout_data_v31/results/models'/f's{mi["seed"]}'/'best.pt';counter,_=rank_load(path);cf_predict=rank_scorer(counter);cf_initial={k:v.clone() for k,v in counter.state_dict().items()}
   traces=[]
   def observe(frame,stage,pool,indices,pf,qf,mask,prior,allowed,gallery):
    traces.append(dict(stage=stage,ids=[t.id for t in pool],indices=list(indices),mask=mask.copy(),prior=prior.copy(),allowed=allowed.copy(),pf=pf.copy(),query=qf.copy()))
   def capture(pf,qf):
    dp,dq=predict(pf,qf);r=traces[-1];reward=r['prior'].copy();reward[r['mask']]+=(dp-dq[:,None])[r['mask']];r['reward']=reward;r['no']=dq.copy();r['pair']=dp.copy()
    if counter is not None:
     cp,cn=cf_predict(pf,qf);cf=r['prior'].copy();cf[r['mask']]+=(cp-cn[:,None])[r['mask']];r['V31_reward']=cf
     with torch.no_grad():ss,nn,alpha,motion,appearance=model(torch.from_numpy(pf),torch.from_numpy(qf),True)
     r.update(alpha=alpha.numpy(),motion=motion.numpy(),appearance=appearance.numpy(),fused=ss.numpy())
    return dp,dq
   t=Tracker(e['info']['fps'],'Learned',capture,observer=observe,max_low_gap=4,gate_mode=mi['gate_mode']);registry={};births={};numeric=[];diagnoses=collections.defaultdict(list);detail_map={};predchecks=0
   for f in range(1,frames+1):
    lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];vec=vectors[lo:hi];owners=owner_frames[f];live_ids={tr.id for tr in t.tracks};snaps={};required={ev['old_track'] for ev in wanted[f]};pre_gallery=copy.deepcopy(t.gallery) if required else {}
    for tid in required:
     tr=registry.get(tid)
     if tr is None:continue
     missing=f-tr.last_seen-1;retained=tid in live_ids and missing<=(t.config.max_missed if tr.confirmed else 0);recent=[own(a[0],a[1]) for a in tr.history[-2:]];gallery_owner=None
     if tid in t.gallery:
      when=t.gallery[tid][2];gh=next((h for h in reversed(tr.history) if h[0]==when),None);gallery_owner=own(when,gh[1]) if gh is not None else None
     snap=dict(track=tr,missing=missing,retained=retained,confirmed=tr.confirmed,recent=recent,gallery_owner=gallery_owner,last_box=tr.box.copy(),last_seen=tr.last_seen)
     if retained:
      before=tr.filter.x.tobytes()+tr.filter.P.tobytes();copied=copy.deepcopy(tr);pb=copied.filter.predict()
      if tr.confirmed and tr.state=='lost':pb=hold_observed_size(pb,tr.box)
      assert before==tr.filter.x.tobytes()+tr.filter.P.tobytes();predchecks+=1;snap.update(predicted=pb,copied=copied)
     snaps[tid]=snap
    traces.clear();start=len(t.events);out=t.update(d,vec);events=t.events[start:];chosen={a['track_id']:a for a in events if a['stage']!='birth'};by_det={a['det_index']:a for a in events};outids={int(r[1]) for r in out}
    for a in events:
     if a['stage']=='birth':births[a['track_id']]=f
    registry.update({tr.id:tr for tr in t.tracks})
    for ff,tid,x,y,x2,y2,ss in out:numeric.append([ff,tid,x,y,x2-x,y2-y,ss,-1,-1,-1])
    for ev in wanted[f]:
     gid=ev['gt_id'];tid=ev['old_track'];s=snaps.get(tid);selected=chosen.get(tid);selected_k=selected['det_index'] if selected else None;selected_owner=owners[selected_k] if selected else None;gg=gt_frames[f];g=gg[(gg[:,1]==gid)&(gg[:,6]!=0)&(gg[:,7]==1)];gbox=g[0,2:6].copy() if len(g)==1 else None
     if gbox is not None:gbox[2:]+=gbox[:2]
     support=np.flatnonzero(iou_matrix([gbox],d[:,:4])[0]>=.5).tolist() if gbox is not None else [];clean=[k for k in support if owners[k]==gid];clean_source=bool(s and s['recent']==[gid,gid] and s['gallery_owner']==gid)
     q=dict(method=mi['name'],seed=mi['seed'],sequence=scene,event_id=ev['event_id'],switch_frame=ev['frame'],frame=f,original_frame=first+f-1,gt_id=gid,old_track=tid,new_track=ev['new_track'],previous_match_frame=ev['previous_match_frame'],unmatched_gap=ev['unmatched_gap'],GT_present=gbox is not None,visibility=float(g[0,8]) if len(g)==1 else None,old_retained=bool(s and s['retained']),old_confirmed=bool(s and s['confirmed']),old_source_clean=clean_source,old_missing=s['missing'] if s else None,old_last_seen=s['last_seen'] if s else None,cached_support=len(support),clean_support=len(clean),eligible_target_count=0,potential_gate_pass_count=0,actual_target_edges=0,valid_target_edges=0,max_target_reward=None,max_target_V31_reward=None,V31_positive_on_V50_veto=False,old_selected_det=selected_k,old_selected_owner=selected_owner,old_selected_stage=selected['stage'] if selected else None,old_selected_reward=None,old_outputs_correct_owner=bool(selected and selected_owner==gid and tid in outids),target_taken_by_other=any(k in by_det and by_det[k]['track_id']!=tid for k in clean),best_target_IoU=None,best_target_cosine=None,best_target_alpha=None,best_target_motion=None,best_target_appearance=None,best_target_no_match=None,best_target_stage=None,category='')
     edge_details=[];actual=[];cf_actual=[]
     if s and s['retained'] and clean:
      overlaps=iou_matrix([s['predicted']],d[:,:4])[0];minimum=np.where(d[:,4]>=t.config.high,t.config.high_iou,t.config.low_iou);allowed=(overlaps>=minimum)[None,:]
      if mi['gate_mode']!='baseline':allowed,_=expand_gate(allowed,[s['copied']],list(range(len(d))),d,vec,pre_gallery,f,mi['gate_mode'])
      eligible=(d[:,4]>=t.config.high)|((d[:,4]>=t.config.low)&(d[:,4]<t.config.high)&(s['missing']<=4))
      q['eligible_target_count']=int(eligible[clean].sum()) if s['confirmed'] else 0;q['potential_gate_pass_count']=int((allowed[0,clean]&eligible[clean]).sum()) if s['confirmed'] else 0;q['best_target_IoU']=max(float(overlaps[k]) for k in clean)
      for tr in traces:
       if tid not in tr['ids']:continue
       i=tr['ids'].index(tid)
       for j,k in enumerate(tr['indices']):
        if selected and selected['stage']==tr['stage'] and k==selected_k:q['old_selected_reward']=float(tr['reward'][i,j])
        if k not in clean or not tr['allowed'][i,j]:continue
        a=dict(stage=tr['stage'],candidate_index=k,owner=owners[k],reward=float(tr['reward'][i,j]),valid=bool(tr['mask'][i,j]),cosine=float(tr['pf'][i,j,0]),IoU=float(tr['pf'][i,j,2]),no_match=float(tr['no'][i]),alpha=None,motion=None,appearance=None,V31_reward=None)
        if counter is not None:
         a.update(alpha=float(tr['alpha'][i,j]) if a['valid'] else None,motion=float(tr['motion'][i,j]) if a['valid'] else None,appearance=float(tr['appearance'][i,j]) if a['valid'] else None,V31_reward=float(tr['V31_reward'][i,j]))
        actual.append(a)
       # Audit competing row edges too; no labels feed back into inference.
       for j,k in enumerate(tr['indices']):
        if tr['allowed'][i,j]:edge_details.append(dict(stage=tr['stage'],candidate_index=k,owner=owners[k],reward=float(tr['reward'][i,j]),valid=bool(tr['mask'][i,j]),score=float(d[k,4]),IoU=float(tr['pf'][i,j,2]),cosine=float(tr['pf'][i,j,0])))
      q['actual_target_edges']=len(actual);q['valid_target_edges']=sum(a['valid'] for a in actual)
      if actual:
       a=max(actual,key=lambda a:a['reward']);q.update(max_target_reward=a['reward'],best_target_cosine=a['cosine'],best_target_alpha=a['alpha'],best_target_motion=a['motion'],best_target_appearance=a['appearance'],best_target_no_match=a['no_match'],best_target_stage=a['stage'])
       cf=[a['V31_reward'] for a in actual if a['valid'] and a['V31_reward'] is not None];q['max_target_V31_reward']=max(cf) if cf else None;q['V31_positive_on_V50_veto']=bool(q['max_target_reward']<=0 and q['max_target_V31_reward'] is not None and q['max_target_V31_reward']>0)
     q['category']=classify(q);diagnoses[ev['event_id']].append(q);all_rows.append(q)
     detail_map[(ev['event_id'],f)]=dict(record=q,GT_box=gbox.tolist() if gbox is not None else None,old_last_box=s['last_box'].tolist() if s else None,old_predicted_box=s['predicted'].tolist() if s and s['retained'] else None,target_boxes=[dict(box=d[k,:4].tolist(),candidate_index=k,owner=owners[k]) for k in clean],old_selected_box=d[selected_k,:4].tolist() if selected else None,actual_target_edges=actual,all_old_track_edges=edge_details)
   reference=np.loadtxt(mi['predictions'][scene],delimiter=',',ndmin=2);now=np.asarray(numeric,float).reshape(-1,10);assert reference.shape==now.shape and reference.tobytes()==now.tobytes(),('Replay mismatch',scene,mi['name'],mi['seed']);assert all(torch.equal(v,initial[k]) for k,v in model.state_dict().items())
   if counter is not None:assert all(torch.equal(v,cf_initial[k]) for k,v in counter.state_dict().items())
   for ev in evs:
    rr=diagnoses[ev['event_id']];at_switch=next(q for q in rr if q['frame']==ev['frame']);first_break=next((q for q in rr if q['GT_present'] and not q['old_outputs_correct_owner']),at_switch);born=births[ev['new_track']];ev.update(new_track_birth=born,new_track_origin=origin(ev,born),switch_category=at_switch['category'],first_break_category=first_break['category'],first_break_frame=first_break['frame'],first_break_V31_positive_on_V50_veto=first_break['V31_positive_on_V50_veto'],switch_V31_positive_on_V50_veto=at_switch['V31_positive_on_V50_veto']);all_events.append(ev)
    for role,q in [('switch',at_switch),('first_break',first_break)]:details.append(dict(role=role,event=ev,**detail_map[(ev['event_id'],q['frame'])]))
   checks.append(dict(sequence=scene,method=mi['name'],seed=mi['seed'],IDSW=expected,reconstructed_CLEAR_IDSW_exact=True,numeric_archive_byte_exact=True,model_unchanged=True,nonmutating_prediction_checks=predchecks));print('AUDITED',scene,mi['name'],mi['seed'],'IDSW',expected,flush=True)
 c.write(c.OUT/'events.csv',all_events);c.save(c.OUT/'details.json',details);c.save(c.OUT/'checks.json',dict(runs=checks,all_18_archives_byte_exact=True,all_849_IDSW_flags_reconstructed=True,training=False,GT_runtime=False,independent_test=False))
 path=c.OUT/'interval_observations.csv.gz'
 with gzip.open(path,'wt',newline='') as h:w=csv.DictWriter(h,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
 print('AUDIT COMPLETE',len(all_events),'events',len(all_rows),'interval observations',flush=True)
if __name__=='__main__':main()
