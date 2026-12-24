"""Additional non-mutating replay probe for the incoming ID at each archived switch."""
import common as c
import numpy as np,torch,csv,json,collections
from tracker import Tracker
from model import load as fusion_load,scorer as fusion_scorer
from network import load as rank_load,scorer as rank_scorer

def main():
 p=c.prepare();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);events=list(csv.DictReader((c.OUT/'events.csv').open()));owner=c.module('v51_incoming_owner',c.ROOT/'recovery_failure_audit_v43/labels.py').owner;results=[];checks=[];details=[]
 for e in p['inputs']:
  scene=e['sequence'];frames=e['info']['validation_frames'];first=e['info']['first_original_frame'];zz=np.load(e['cache']);z={k:zz[k] for k in zz.files};zz.close();vecs=np.load(e['features'])['reid'];gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2);lookup={};owners={};present={}
  for f in range(1,frames+1):
   gg=gt[gt[:,0]==first+f-1];lo,hi=z['offsets'][f-1:f+1];owners[f]=[owner(b[:4],gg) for b in z['boxes'][lo:hi]];lookup[f]={};present[f]=set(gg[(gg[:,6]!=0)&(gg[:,7]==1),1].astype(int))
   for b,o in zip(z['boxes'][lo:hi,:4],owners[f]):lookup[f].setdefault(np.asarray(b,np.float64).tobytes(),o)
  def own(f,b):return lookup[f].get(np.asarray(b,np.float64).tobytes())
  for mi in p['methods']:
   evs=[r for r in events if r['sequence']==scene and r['method']==mi['name'] and int(r['seed'])==mi['seed']];byframe=collections.defaultdict(list)
   for r in evs:byframe[int(r['frame'])].append(r)
   m,_=(fusion_load if mi['name']=='hard_replay' else rank_load)(mi['model']);predict=(fusion_scorer if mi['name']=='hard_replay' else rank_scorer)(m);initial={k:v.clone() for k,v in m.state_dict().items()};counter=None
   if mi['name']=='hard_replay':counter,_=rank_load(c.ROOT/'shared_yolov8_motion/rollout_data_v31/results/models'/f's{mi["seed"]}'/'best.pt');cf_predict=rank_scorer(counter);counter_initial={k:v.clone() for k,v in counter.state_dict().items()}
   traces=[]
   def observer(frame,stage,pool,indices,pf,qf,mask,prior,allowed,gallery):traces.append(dict(stage=stage,ids=[t.id for t in pool],indices=list(indices),pf=pf.copy(),query=qf.copy(),mask=mask.copy(),allowed=allowed.copy(),prior=prior.copy()))
   def capture(pf,qf):
    dp,dq=predict(pf,qf);r=traces[-1];reward=r['prior'].copy();reward[r['mask']]+=(dp-dq[:,None])[r['mask']];r['reward']=reward;r['no']=dq.copy()
    if counter is not None:
     cp,cn=cf_predict(pf,qf);cf=r['prior'].copy();cf[r['mask']]+=(cp-cn[:,None])[r['mask']];r['V31_reward']=cf
     with torch.no_grad():_,_,alpha,motion,appearance=m(torch.from_numpy(pf),torch.from_numpy(qf),True)
     r.update(alpha=alpha.numpy(),motion=motion.numpy(),appearance=appearance.numpy())
    return dp,dq
   t=Tracker(e['info']['fps'],'Learned',capture,observer=observer,max_low_gap=4,gate_mode=mi['gate_mode']);numeric=[]
   for f in range(1,frames+1):
    snaps={};before={tr.id:tr for tr in t.tracks}
    for r in byframe[f]:
     tid=int(r['new_track']);tr=before.get(tid);past_gt=int(r['prior_new_track_GT']) if r['prior_new_track_GT'] else None
     if tr is not None:
      recent=[own(h[0],h[1]) for h in tr.history[-2:]];gal=None
      if tid in t.gallery:
       when=t.gallery[tid][2];gh=next((h for h in reversed(tr.history) if h[0]==when),None);gal=own(when,gh[1]) if gh is not None else None
      snaps[tid]=dict(recent=recent,gallery_owner=gal,clean=bool(past_gt is not None and recent==[past_gt,past_gt] and gal==past_gt),last_seen=tr.last_seen,confirmed=tr.confirmed,observations=[dict(frame=h[0],original_frame=first+h[0]-1,box=h[1].tolist(),owner=own(h[0],h[1])) for h in tr.history[-2:]])
    traces.clear();lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];beg=len(t.events);out=t.update(d,vecs[lo:hi]);chosen={r['track_id']:r for r in t.events[beg:]}
    for ff,tid,x,y,x2,y2,ss in out:numeric.append([ff,tid,x,y,x2-x,y2-y,ss,-1,-1,-1])
    for r in byframe[f]:
     tid=int(r['new_track']);gid=int(r['gt_id']);past_gt=int(r['prior_new_track_GT']) if r['prior_new_track_GT'] else None;event=chosen[tid];k=event['det_index'];snap=snaps.get(tid,{});o=owners[f][k];edges=[];selected_edge=None
     for tr in traces:
      if tid not in tr['ids']:continue
      i=tr['ids'].index(tid)
      for j,kk in enumerate(tr['indices']):
       if not tr['allowed'][i,j]:continue
       a=dict(stage=tr['stage'],candidate_index=kk,owner=owners[f][kk],valid=bool(tr['mask'][i,j]),reward=float(tr['reward'][i,j]),no_match=float(tr['no'][i]),IoU=float(tr['pf'][i,j,2]),cosine=float(tr['pf'][i,j,0]),alpha=None,motion=None,appearance=None,V31_reward=None,pair_features=tr['pf'][i,j].tolist(),query_features=tr['query'][i].tolist())
       if counter is not None and a['valid']:a.update(alpha=float(tr['alpha'][i,j]),motion=float(tr['motion'][i,j]),appearance=float(tr['appearance'][i,j]),V31_reward=float(tr['V31_reward'][i,j]))
       edges.append(a)
       if tr['stage']==event['stage'] and kk==k:selected_edge=a
     correct=[a for a in edges if past_gt is not None and a['owner']==past_gt];best=max(correct,key=lambda a:a['reward']) if correct else None;clean_cross=bool(past_gt is not None and past_gt!=gid and o==gid and snap.get('clean'))
     q=dict(method=mi['name'],seed=mi['seed'],sequence=scene,event_id=int(r['event_id']),frame=f,original_frame=first+f-1,gt_id=gid,incoming_track=tid,prior_incoming_GT=past_gt,new_track_origin=r['new_track_origin'],selected_stage=event['stage'],selected_owner=o,incoming_clean_for_prior_GT=bool(snap.get('clean')),incoming_recent_owners=json.dumps(snap.get('recent')),incoming_last_seen=snap.get('last_seen'),incoming_missing=f-snap['last_seen']-1 if snap else None,incoming_gallery_owner=snap.get('gallery_owner'),clean_cross_person_proxy=clean_cross,prior_GT_currently_annotated=bool(past_gt is not None and past_gt in present[f]),prior_GT_allowed_edges=len(correct),max_prior_GT_reward=best['reward'] if best else None,selected_reward=selected_edge['reward'] if selected_edge else None,selected_V31_reward=selected_edge['V31_reward'] if selected_edge else None,selected_IoU=selected_edge['IoU'] if selected_edge else None,selected_cosine=selected_edge['cosine'] if selected_edge else None,selected_alpha=selected_edge['alpha'] if selected_edge else None,selected_motion=selected_edge['motion'] if selected_edge else None,selected_appearance=selected_edge['appearance'] if selected_edge else None,selected_no_match=selected_edge['no_match'] if selected_edge else None,V31_would_veto_selected_score=bool(selected_edge and selected_edge['V31_reward'] is not None and selected_edge['V31_reward']<=0),reason='')
     if event['stage']=='confirmation':q['reason']='tentative_confirmation_not_neural_stage'
     elif o is None:q['reason']='selected_detection_owner_ambiguous'
     elif past_gt is None:q['reason']='incoming_track_no_prior_CLEAR_GT'
     elif not snap.get('clean'):q['reason']='incoming_history_or_gallery_uncertain'
     elif clean_cross:
      if best is None:q['reason']='clean_cross_no_prior_person_edge'
      elif selected_edge and selected_edge['reward']>best['reward']+1e-8:q['reason']='clean_cross_wrong_person_higher_row_reward'
      else:q['reason']='clean_cross_global_assignment_competition'
     else:q['reason']='prior_CLEAR_GT_same_or_unresolved'
     results.append(q);details.append(dict(record=q,edges=edges,selected_box=d[k,:4].tolist(),GT_rows=gt[gt[:,0]==first+f-1].tolist(),incoming_observations=snap.get('observations',[])))
   reference=np.loadtxt(mi['predictions'][scene],delimiter=',',ndmin=2);now=np.asarray(numeric,float);assert now.shape==reference.shape and now.tobytes()==reference.tobytes();assert all(torch.equal(v,initial[k]) for k,v in m.state_dict().items())
   if counter is not None:assert all(torch.equal(v,counter_initial[k]) for k,v in counter.state_dict().items())
   checks.append(dict(sequence=scene,method=mi['name'],seed=mi['seed'],archive_byte_exact=True,model_unchanged=True));print('INCOMING PROBED',scene,mi['name'],mi['seed'],flush=True)
 c.write(c.OUT/'incoming.csv',results);c.save(c.OUT/'incoming_details.json',details);c.save(c.OUT/'incoming_checks.json',dict(runs=checks,events=len(results),source_sha256=c.sha(c.HERE/'incoming_probe.py'),GT_runtime=False,score_counterfactual_not_intervention=True));print('INCOMING COMPLETE',len(results),flush=True)
if __name__=='__main__':main()
