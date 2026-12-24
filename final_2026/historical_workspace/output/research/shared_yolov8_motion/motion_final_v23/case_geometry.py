from pathlib import Path
import json,csv,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';DATA=Path.home()/'Downloads/MOT17/train'
def overlap(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);inter=np.maximum(np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]),0).prod();union=np.maximum(a[2:]-a[:2],0).prod()+np.maximum(b[2:]-b[:2],0).prod()-inter;return float(inter/union) if union>0 else 0.
def main():
    plan=json.loads((OUT/'plan.json').read_text());stats=list(csv.DictReader((OUT/'case_summary.csv').open()));rows=[]
    for c in plan['cases']:
        ev=json.loads((OUT/'cases'/c['case']/'runtime.json').read_text());on=next(r for r in stats if r['case']==c['case'] and r['mode']=='ON');tid=c['intervention_track_id'];newid=int(on['event_matched_ID']);oldout=next((r for r in ev['ON']['outputs'] if r[1]==tid),None);newout=next(r for r in ev['ON']['outputs'] if r[1]==newid);gt=np.loadtxt(DATA/c['scene']/'gt/gt.txt',delimiter=',',ndmin=2);g=gt[(gt[:,0]==c['original_event_frame'])&(gt[:,1]==c['GT_id'])][0];gb=g[2:6].copy();gb[2:]+=gb[:2];assigned={}
        for stage in ev['ON']['stages']:
            for i,j in stage['pairs']:assigned[stage['track_ids'][i]]=dict(stage=stage['stage'],det=stage['det_indices'][j],minimum=stage['minimum'],assignment_IoU=stage['overlap'][i][j])
        winner=assigned[newid];winnerbox=ev['detections'][winner['det']][:4];oldpred=np.array(ev['meta_before']['KF_prediction']);detail=next((r for r in ev['ON']['details'] if r['track_id']==tid),None)
        if detail is not None:
            wh=np.asarray(ev['meta_before']['box'])[2:]-np.asarray(ev['meta_before']['box'])[:2];delta=np.array([detail['dx'],detail['dy']])*wh;oldpred+=np.tile(delta,2)
        ov=overlap(oldpred,winnerbox);win_stage=next(s for s in ev['ON']['stages'] if s['stage']==winner['stage']);inpool=tid in win_stage['track_ids'];old=assigned.get(tid)
        if not inpool:reason='previous_ID_not_in_winning_stage_pool'
        elif ov<winner['minimum']:reason='previous_ID_prediction_fails_winning_box_gate'
        elif old is None:reason='previous_ID_unmatched_due_to_one_to_one_competition'
        else:reason='previous_ID_assigned_another_detection'
        drop=OUT/'tracking'/c['phase']/'MOT17/trackers'/f's{plan["seed"]}_r640_drop_{c["case"]}'/'data'/f'{c["scene"]}.txt';base=OUT/'tracking'/c['phase']/'MOT17/trackers'/f's{plan["seed"]}_r640_a025'/'data'/f'{c["scene"]}.txt';a=np.loadtxt(base,delimiter=',',ndmin=2);b=np.loadtxt(drop,delimiter=',',ndmin=2);same=a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
        rows.append(dict(case=c['case'],scene=c['scene'],original_frame=c['original_event_frame'],GT_id=c['GT_id'],GT_visibility=float(g[8]),GT_match_gap=int(on['event_frame'])-int(on['previous_matched_frame']),previous_ON_ID=tid,previous_track_runtime_elapsed=None if detail is None else detail['elapsed'],previous_ID_outputs_current_frame=oldout is not None,previous_ID_output_GT_IoU=None if oldout is None else overlap(oldout[2:6],gb),new_ON_ID=newid,new_ID_output_GT_IoU=overlap(newout[2:6],gb),previous_ID_assignment_stage=None if old is None else old['stage'],winning_stage=winner['stage'],previous_ID_in_winning_pool=inpool,previous_prediction_IoU_with_winning_box=ov,winning_gate=winner['minimum'],mechanism=reason,disabled_correction_pixels=None if detail is None else detail['correction_pixels'],drop_entire_sequence_outputs_identical_ON=same))
    with (OUT/'case_geometry.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (OUT/'case_geometry.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
