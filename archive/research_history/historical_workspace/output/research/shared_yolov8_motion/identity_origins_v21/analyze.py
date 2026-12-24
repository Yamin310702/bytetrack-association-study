"""Offline origin diagnoses for the fixed V20 training subset."""
from pathlib import Path
import sys,json,csv,collections,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';OLD=HERE.parent/'assignment_rivalry_v20/results'
sys.path.insert(0,str(HERE.parent/'assignment_rivalry_v20'));from analyze import owner,DATA
from assignment import iou_matrix

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return list(csv.DictReader(p.open()))
def write(p,rows):
    with p.open('w',newline='') as f:
        if rows:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    plan=json.loads((OUT/'plan.json').read_text());birthpairs=read(OUT/'duplicate_pairs.csv');episodes=read(OUT/'drift_episodes.csv');births=[];drifts=[];scene_data={}
    for scene in plan['scenes']:
        checks=json.loads((OUT/scene/'complete.json').read_text());assert checks['cached_replay_byte_exact_V20'];assert digest(OUT/scene/'inspection.json')==checks['inspection_sha256'];assert digest(OUT/scene/'events.json')==checks['events_sha256']
        gt=np.loadtxt(DATA/scene/'gt/gt.txt',delimiter=',',ndmin=2);assert digest(DATA/scene/'gt/gt.txt')==plan['sources'][scene]['gt_sha256'];gts={int(f):gt[gt[:,0]==f] for f in np.unique(gt[:,0])};inspection={x['frame']:x for x in json.loads((OUT/scene/'inspection.json').read_text())};history=json.loads((OLD/scene/'history.json').read_text());events=json.loads((OUT/scene/'events.json').read_text());event_lookup={(e['frame'],e['track_id']):e for e in events};scene_data[scene]=(gts,inspection,history,event_lookup)
    for row in birthpairs:
        scene=row['scene'];gid=int(row['GT_person']);old=int(row['older_track']);new=int(row['newer_track']);frame=int(row['newer_birth_frame']);gts,inspection,history,events=scene_data[scene];snap=inspection[frame];boxes=np.asarray(snap['boxes']);event=events[(frame,new)];assert event['stage']=='birth';k=event['det_index'];bowner=owner(boxes[k,:4],gts[frame]);oldmeta=next((t for t in snap['before_tracks'] if t['track_id']==old),None);oldevent=events.get((frame,old));hs=next(s for s in snap['stages'] if s['stage']=='high');pred_iou=None;base_iou=None;old_current_owner=None;old_det_overlap=None;old_last_seen=None;old_state=None
        if oldmeta:
            old_last_seen=oldmeta['last_seen'];old_state=oldmeta['state'];base_iou=float(iou_matrix([oldmeta['KF_only_prediction']],boxes[[k],:4])[0,0])
        if old in hs['track_ids']:
            i=hs['track_ids'].index(old);j=hs['indices'].index(k);pred_iou=float(hs['overlap'][i][j])
        if oldevent:
            old_current_owner=owner(boxes[oldevent['det_index'],:4],gts[frame])['owner'];old_det_overlap=float(iou_matrix(boxes[[k],:4],boxes[[oldevent['det_index']],:4])[0,0])
        simultaneous=row['simultaneous_birth']=='True'
        if simultaneous:mechanism='simultaneous_birth'
        elif oldevent is not None and old_current_owner==gid:mechanism='older_already_matched_same_person'
        elif oldmeta and oldmeta['confirmed'] and pred_iou is not None and pred_iou<hs['minimum']:
            mechanism='old_track_gate_blocked_no_same_person_output'
        elif oldmeta and not oldmeta['confirmed']:mechanism='older_tentative'
        elif oldevent is not None:mechanism='older_matched_other_or_unknown'
        else:mechanism='other_or_unresolved'
        if pred_iou is not None and pred_iou>=hs['minimum']:assert oldevent is not None,'Free eligible old track + unused high box would contradict max-cardinality assignment'
        births.append(dict(scene=scene,GT_person=gid,older_track=old,newer_track=new,birth_frame=frame,first_competition_frame=int(row['first_competition_frame']),query_events=int(row['query_events']),mechanism=mechanism,birth_owner=bowner['owner'],birth_owner_kind=bowner['kind'],birth_score=float(boxes[k,4]),older_previous_state=old_state,older_last_seen=old_last_seen,older_elapsed=None if old_last_seen is None else frame-old_last_seen,older_match_stage=None if oldevent is None else oldevent['stage'],older_current_GT=old_current_owner,older_IoU_with_new_birth=pred_iou,older_KF_only_IoU_with_new_birth=base_iou,old_output_vs_birth_detection_IoU=old_det_overlap,birth_det_index=k))
    for row in episodes:
        scene=row['scene'];tid=int(row['track_id']);oldgid=int(row['old_stable_GT']);newgid=int(row['new_stable_GT']);frame=int(row['first_observation']);gts,inspection,history,events=scene_data[scene];snap=inspection[frame];boxes=np.asarray(snap['boxes']);event=events[(frame,tid)];assert event['stage']!='birth';k=event['det_index'];assert owner(boxes[k,:4],gts[frame])==dict(kind='person',owner=newgid);s=next(s for s in snap['stages'] if s['stage']==event['stage']);i=s['track_ids'].index(tid);j=s['indices'].index(k);ov=np.asarray(s['overlap']);pred=np.asarray(s['predictions'][i]);meta=next(t for t in snap['before_tracks'] if t['track_id']==tid);oldcols=[jj for jj,det in enumerate(s['indices']) if owner(boxes[det,:4],gts[frame])==dict(kind='person',owner=oldgid)];allold=[kk for kk,b in enumerate(boxes) if owner(b[:4],gts[frame])==dict(kind='person',owner=oldgid)];allowed=[jj for jj in oldcols if ov[i,jj]>=s['minimum']];oldgt=gts[frame][(gts[frame][:,1]==oldgid)&(gts[frame][:,6]!=0)&(gts[frame][:,7]==1)];base_iou=float(iou_matrix([meta['KF_only_prediction']],boxes[[k],:4])[0,0]);prior=history[str(tid)];labels=[owner(h['box'],gts[h['frame']]) for h in prior];earlier=[h['frame'] for h,l in zip(prior,labels) if h['frame']<frame and l==dict(kind='person',owner=oldgid)];lastold=max(earlier) if earlier else None;ambiguous=sum(lastold is not None and lastold<h['frame']<frame and l['kind']=='unknown' for h,l in zip(prior,labels));previous_owner=owner(meta['source_box'],gts[meta['last_seen']]);previous_owner_kind=previous_owner['kind']
        gtboxes=gts[frame][:,2:6].copy();gtboxes[:,2:]+=gtboxes[:,:2];gtoverlap=iou_matrix(boxes[[k],:4],gtboxes)[0];validperson=(gts[frame][:,6]!=0)&(gts[frame][:,7]==1);rank=np.sort(gtoverlap[validperson])[::-1];new_overlap=float(gtoverlap[gts[frame][:,1]==newgid].max());old_overlap=float(gtoverlap[gts[frame][:,1]==oldgid].max());top2_margin=float(rank[0]-rank[1]) if len(rank)>1 else float(rank[0])
        routes=[]
        for olddet in allold:
            matches=[(ss['stage'],ss['track_ids'][ii]) for ss in snap['stages'] for ii,jj in ss['pairs'] if ss['indices'][jj]==olddet]
            routes.append(dict(det_index=olddet,score=float(boxes[olddet,4]),assigned=matches))
        if not allold:mechanism='no_unique_detection_for_previous_person'
        elif not oldcols:mechanism='previous_person_detection_outside_stage'
        elif not allowed:mechanism='previous_person_detection_gate_blocked'
        else:mechanism='previous_person_feasible_but_not_selected'
        drifts.append(dict(scene=scene,track_id=tid,anchor_GT=int(row['anchor_GT']),previous_stable_GT=oldgid,new_stable_GT=newgid,first_reliable_new_observation=frame,established_frame=int(row['established_frame']),last_reliable_previous_person_frame=lastold,intermediate_unknown_observations=ambiguous,source_frame=meta['last_seen'],source_owner=previous_owner['owner'],source_owner_kind=previous_owner_kind,stage=event['stage'],elapsed=event['elapsed'],selected_det_index=k,selected_IoU=float(ov[i,j]),selected_detection_IoU_new_GT=new_overlap,selected_detection_IoU_previous_GT=old_overlap,top_two_person_GT_IoU_margin=top2_margin,KF_only_selected_IoU=base_iou,motion_changes_selected_gate_pass=base_iou<s['minimum']<=ov[i,j],old_GT_present=len(oldgt)>0,old_GT_visibility=None if not len(oldgt) else float(oldgt[0,8]),old_detection_routes=json.dumps(routes),old_detections_all=len(allold),old_detections_in_stage=len(oldcols),old_detections_gate_eligible=len(allowed),max_old_IoU_in_stage=None if not oldcols else float(ov[i,oldcols].max()),mechanism=mechanism,subsequent_rivalry_queries=int(row['query_events'])))
    write(OUT/'birth_origins.csv',births);write(OUT/'drift_origins.csv',drifts)
    def count(rows,k):return dict(collections.Counter(r[k] for r in rows))
    summary=dict(duplicate_pairs=len(births),unique_new_births=len({(r['scene'],r['newer_track']) for r in births}),duplicate_query_events=sum(r['query_events'] for r in births),birth_mechanisms=count(births,'mechanism'),birth_owner_kinds=count(births,'birth_owner_kind'),drift_episodes=len(drifts),drift_query_events=sum(r['subsequent_rivalry_queries'] for r in drifts),drift_mechanisms=count(drifts,'mechanism'),drift_source_owner_kind=count(drifts,'source_owner_kind'),motion_needed_to_cross_new_person_gate=sum(r['motion_changes_selected_gate_pass'] for r in drifts),old_person_GT_present_at_transition=sum(r['old_GT_present'] for r in drifts),old_person_detection_present=sum(r['old_detections_all']>0 for r in drifts),old_person_gate_eligible=sum(r['old_detections_gate_eligible']>0 for r in drifts),drift_selected_GT_margin_below_point1=sum(r['top_two_person_GT_IoU_margin']<.1 for r in drifts),no_training=True,no_validation_evaluation_runs=True)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
