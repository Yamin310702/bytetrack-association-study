"""Offline geometry decomposition; no alternative tracker or improvement claim."""
import csv,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from assignment import iou_matrix
OUT=HERE/'results/every_frame_audit/lost26_cases'


def overlap(a,b):return float(iou_matrix([a],[b])[0,0])


def main():
    geometry=json.loads((OUT/'case_geometry.json').read_text())
    rows=[]
    for q in geometry:
        if q['phase']!='confirmation':continue
        p,last,d=map(lambda x:np.array(q[x],float),['prediction','lastbox','chosen_box'])
        pc=(p[:2]+p[2:])/2;lc=(last[:2]+last[2:])/2
        ps=p[2:]-p[:2];ls=last[2:]-last[:2];ds=d[2:]-d[:2]
        holdsize=np.r_[pc-ls/2,pc+ls/2]
        holdcenter=np.r_[lc-ps/2,lc+ps/2]
        rows.append(dict(case_id=q['case_id'],sequence=q['sequence'],original_frame=q['original_frame'],
            predicted_width=float(ps[0]),predicted_height=float(ps[1]),
            last_observed_width=float(ls[0]),last_observed_height=float(ls[1]),
            detection_width=float(ds[0]),detection_height=float(ds[1]),
            actual_prediction_IoU=overlap(p,d),last_observed_box_IoU=overlap(last,d),
            prediction_center_last_observed_size_IoU=overlap(holdsize,d),
            last_observed_center_predicted_size_IoU=overlap(holdcenter,d),
            caution='One edge geometry only; not a tracker rerun or proven IDSW reduction'))
    with (OUT/'geometry_decomposition.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=dict(cases=26,actual_prediction_gate_pass=sum(q['actual_prediction_IoU']>=.30 for q in rows),
        last_observed_box_gate_pass=[q['case_id'] for q in rows if q['last_observed_box_IoU']>=.30],
        prediction_center_last_observed_size_gate_pass=[q['case_id'] for q in rows if q['prediction_center_last_observed_size_IoU']>=.30],
        last_observed_center_predicted_size_gate_pass=[q['case_id'] for q in rows if q['last_observed_center_predicted_size_IoU']>=.30],
        caveat='GT not used to construct these boxes; target event selection is retrospective. Counterfactual edges do not establish full assignment feasibility or generalization.')
    (OUT/'geometry_checks.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
