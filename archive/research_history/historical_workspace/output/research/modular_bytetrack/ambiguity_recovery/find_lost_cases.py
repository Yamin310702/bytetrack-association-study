"""Trace all 26 E2 confirmation IDSWs whose old ID remains lost in buffer.
Audit both the NEW-ID birth frame and the confirmation frame. No tracker edits.
"""
import csv,hashlib,io,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import recovery_tracker as runtime
from kalman import KalmanFilter as BaseKalman,measurement
from assignment import iou_matrix
AUDIT=HERE/'results/every_frame_audit'
OUT=AUDIT/'lost26_cases'
ROOT=HERE.parent.parent
Y8=HERE.parent/'yolov8n_study/results'


def read(path):return list(csv.DictReader(path.open()))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,rows):
    if not rows:path.write_text('');return
    keys=list(dict.fromkeys(k for q in rows for k in q))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


class ProbeKalman(BaseKalman):
    def predict(self):
        result=super().predict()
        self.probe_box=result.copy();self.probe_x=self.x.copy();self.probe_P=self.P.copy();self.probe_R=self.R.copy()
        return result


def ov(a,b):return float(iou_matrix([a],[b])[0,0])


def main():
    OUT.mkdir(exist_ok=True)
    selected=[q for q in read(AUDIT/'IDSW_previous_track_status.csv') if q['variant']=='E2_margin010' and q['stage']=='confirmation' and q['old_track_current_status']=='lost']
    assert len(selected)==26
    archived_events=[q for q in read(HERE/'results/events.csv') if q['variant']=='E2_margin010']
    event_lookup={(q['sequence'],int(q['frame']),int(q['track_id'])):q for q in archived_events}
    birth_lookup={(q['sequence'],int(q['track_id'])):q for q in archived_events if q['stage']=='birth'}
    associations=[q for q in read(AUDIT/'all_associations.csv') if q['variant']=='E2_margin010']
    association_lookup={(q['sequence'],int(q['frame']),int(q['track_id'])):q for q in associations}
    hits_byframe=defaultdict(list)
    for q in associations:
        if q['current_GT']!='':hits_byframe[q['sequence'],int(q['frame'])].append((int(q['track_id']),int(q['current_GT'])))
    for n,q in enumerate(selected,1):
        q['case_id']=f'L{n:02d}'
        birth=birth_lookup[q['sequence'],int(q['track_id'])]
        q['new_birth_frame']=int(birth['frame']);q['new_birth_det']=int(birth['det_index'])
        assert q['new_birth_frame']==int(q['frame'])-1
    write(OUT/'selected_26.csv',selected)
    split=json.loads((ROOT/'official_controlled_comparison_review/split_info.json').read_text())
    source_paths=[HERE/'recovery_tracker.py',HERE/'ambiguity.py',HERE.parent/'kalman.py',HERE.parent/'assignment.py',HERE.parent/'modular_tracker.py']
    before={str(p):sha(p) for p in source_paths}
    runtime.KalmanFilter=ProbeKalman
    phases=[];candidate_rows=[];exact={};plot_cases=[]
    for scene,info in split.items():
        cases=[q for q in selected if q['sequence']==scene]
        targets=defaultdict(list)
        for q in cases:
            targets[q['new_birth_frame']].append((q,'birth'))
            targets[int(q['frame'])].append((q,'confirmation'))
        rawgt=np.loadtxt(ROOT/'detector_pipeline_swap/results/common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2)
        gt={(int(q[0]),int(q[1])):np.array([q[2],q[3],q[2]+q[4],q[3]+q[5]]) for q in rawgt if q[6]!=0 and int(q[7])==1}
        cache=Y8/'cache'/(scene+'.npz')
        assert sha(cache)==json.loads(cache.with_suffix('.json').read_text())['cache_sha256']
        with np.load(cache) as f:boxes,offsets=f['boxes'],f['offsets']
        t=runtime.Tracker(runtime.Config(low_recovery_gap=1,recovery_margin=.10,max_missed=info['fps']))
        owners={};exports=[]
        for frame,(aa,zz) in enumerate(zip(offsets[:-1],offsets[1:],strict=True),1):
            det=boxes[aa:zz]
            pre={x.id:dict(track=x,last_seen=x.last_seen,box=x.box.copy(),state=x.state,confirmed=x.confirmed) for x in t.tracks}
            first_event=len(t.events)
            for f,tid,x,y,r,b,s in t.update(det):exports.append([f,tid,x,y,r-x,b-y,s,-1,-1,-1])
            actual=t.events[first_event:];actual_by_det={e['det_index']:e for e in actual}
            for q,phase in targets[frame]:
                oldid,newid,gid=map(int,[q['gt_previous_track_id'],q['track_id'],q['current_GT']])
                old=pre[oldid];obj=old['track'];g=gt.get((frame,gid))
                assert old['confirmed'] and frame-old['last_seen']-1<=info['fps']
                current=event_lookup[scene,frame,newid]
                assert current['stage']==phase and oldid not in [e['track_id'] for e in actual]
                chosen=int(current['det_index']);pred=obj.filter.probe_box.copy();lastbox=old['box']
                pred_det=ov(pred,det[chosen,:4]);last_det=ov(lastbox,det[chosen,:4])
                assert det[chosen,4]>=.60 and pred_det<.30
                prior_owner=owners.get(oldid)
                last_event=association_lookup.get((scene,old['last_seen'],oldid))
                overlap=iou_matrix([g],det[:,:4])[0] if g is not None else None
                best=int(np.argmax(overlap)) if overlap is not None and len(overlap) else None
                residual=measurement(det[chosen,:4])-obj.filter.probe_x[:4]
                S=obj.filter.probe_P[:4,:4]+obj.filter.probe_R
                row=dict(case_id=q['case_id'],sequence=scene,phase=phase,frame=frame,
                    original_frame=info['first_original_frame']+frame-1,target_GT=gid,old_track_id=oldid,new_track_id=newid,
                    old_last_seen_frame=old['last_seen'],old_last_seen_original=info['first_original_frame']+old['last_seen']-1,
                    missed_frames_before=frame-old['last_seen']-1,buffer_frames=info['fps'],old_high_pool_eligible=True,
                    chosen_det_index=chosen,chosen_score=float(det[chosen,4]),
                    old_prediction_chosen_IoU=pred_det,old_lastbox_chosen_IoU=last_det,
                    old_prediction_gate_pass=pred_det>=.30,lastbox_would_pass_same_gate=last_det>=.30,
                    target_GT_present=g is not None,chosen_box_GT_IoU=ov(det[chosen,:4],g) if g is not None else '',
                    old_prediction_GT_IoU=ov(pred,g) if g is not None else '',
                    old_lastbox_GT_IoU=ov(lastbox,g) if g is not None else '',
                    best_target_detection_IoU=float(overlap[best]) if best is not None else '',
                    best_target_det_index=best if best is not None else '',
                    old_last_CLEAR_GT=prior_owner[0] if prior_owner else '',
                    old_last_CLEAR_frame=prior_owner[1] if prior_owner else '',
                    old_last_CLEAR_matches_target=prior_owner[0]==gid if prior_owner else '',
                    old_last_update_stage=last_event['stage'] if last_event else '',
                    old_last_update_outcome=last_event['outcome'] if last_event else '',
                    predicted_cx=float(obj.filter.probe_x[0]),predicted_cy=float(obj.filter.probe_x[1]),
                    predicted_vx=float(obj.filter.probe_x[4]),predicted_vy=float(obj.filter.probe_x[5]),
                    predicted_center_GT_error=float(np.linalg.norm(obj.filter.probe_x[:2]-measurement(g)[:2])) if g is not None else '',
                    selected_innovation_NIS=float(residual@np.linalg.solve(S,residual)),
                    immediate_mechanism='old prediction / chosen high box IoU below .30; retained old ID cannot take this edge',
                    target_supported=g is not None and float(overlap[best])>=.50)
                phases.append(row)
                for k in range(len(det)):
                    if (overlap is not None and overlap[k]>=.50) or k==chosen:
                        assigned=actual_by_det.get(k)
                        candidate_rows.append(dict(case_id=q['case_id'],sequence=scene,phase=phase,frame=frame,
                            original_frame=row['original_frame'],det_index=k,score=float(det[k,4]),high=bool(det[k,4]>=.60),
                            target_GT_IoU=float(overlap[k]) if overlap is not None else '',
                            old_prediction_IoU=ov(pred,det[k,:4]),old_lastbox_IoU=ov(lastbox,det[k,:4]),
                            old_high_gate_pass=det[k,4]>=.60 and ov(pred,det[k,:4])>=.30,
                            assigned_track=assigned['track_id'] if assigned else '',assigned_stage=assigned['stage'] if assigned else '',
                            chosen_by_new_ID=k==chosen))
                plot_cases.append(dict(**row,prediction=pred.tolist(),lastbox=lastbox.tolist(),chosen_box=det[chosen,:4].tolist(),
                    target_box=g.tolist() if g is not None else None,
                    last_seen_target_box=gt.get((old['last_seen'],gid)).tolist() if (old['last_seen'],gid) in gt else None))
            for tid,gid in hits_byframe[scene,frame]:owners[tid]=(gid,frame)
        stream=io.StringIO(newline='');csv.writer(stream).writerows(exports)
        assert stream.getvalue().encode()==(HERE/'results/MOT17/trackers/E2_margin010/data'/(scene+'.txt')).read_bytes()
        exact[scene]=True
        print(scene,'lost cases',len(cases),'full-scene E2 replay byte-exact',flush=True)
    assert len(phases)==52 and all(not q['old_prediction_gate_pass'] for q in phases)
    assert all(sha(p)==before[str(p)] for p in source_paths)
    write(OUT/'birth_and_confirmation_trace.csv',phases);write(OUT/'target_support_candidates.csv',candidate_rows)
    write(OUT/'confirmation_26.csv',[q for q in phases if q['phase']=='confirmation'])
    (OUT/'case_geometry.json').write_text(json.dumps(plot_cases,indent=2))
    summary=dict(scope='Exactly 26 E2 confirmation-stage CLEAR IDSWs with old_track_current_status=lost; not 26 unique people/tracks and not all ID switches.',
        cases=26,phase_records=52,all52_old_predictions_fail_chosen_high_box_IoU_gate=True,
        all7_instrumented_E2_exports_byte_exact=exact,source_unchanged=True,source_sha256=before,
        counts_by_scene=dict(Counter(q['sequence'] for q in selected)),
        confirmation_lastbox_gate_pass=sum(q['lastbox_would_pass_same_gate'] for q in phases if q['phase']=='confirmation'),
        birth_lastbox_gate_pass=sum(q['lastbox_would_pass_same_gate'] for q in phases if q['phase']=='birth'),
        confirmation_old_last_CLEAR_different_GT=sum(q['old_last_CLEAR_matches_target'] is False for q in phases if q['phase']=='confirmation'),
        note='Gate-failure is the immediate code mechanism, not a unique physical cause. Last-box passing is an offline counterfactual edge check, not a rerun improvement or guaranteed feasible identity assignment. GT only offline.',
        audit_script_sha256=sha(Path(__file__)))
    (OUT/'checks.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
