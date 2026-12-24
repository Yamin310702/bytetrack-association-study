"""Past/current-only diagnostic features, joined with posthoc recovery outcomes.
Not training data for a new model here;09/13 remain reused development scenes.
"""
from boot import c,OUT,METHOD
import json,csv,torch,numpy as np
from fusion import load,scorer
from assignment import iou_matrix
from trace_tracker import Tracker
def main():
 p=c.verify();torch.set_num_threads(1);cases=json.loads((OUT/'candidate_plan.json').read_text())['cases']
 with (OUT/'diagnostic_metrics.csv').open() as h:results={r['case']:r for r in csv.DictReader(h)}
 rows=[]
 for e in p['inputs']:
  seed=e['seed'];seq=e['sequence'];m,_=load(c.OUT/'models'/METHOD/f's{seed}'/'best.pt');t=Tracker(e['info']['fps'],'Learned',scorer(m),max_low_gap=4,gate_mode='baseline')
  with np.load(e['cache']) as zz:z={k:zz[k] for k in zz.files}
  for f in range(1,e['info']['validation_frames']+1):
   lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];v=z['reid'][lo:hi];gallery=dict(t.gallery);t.update(d,v)
   for case in [r for r in cases if r['seed']==seed and r['sequence']==seq and r['frame']==f]:
    k=case['det_index'];tid=case['track_id'];s=next(s for s in t.trace_before if s['id']==tid);pred=t.trace_predictions[tid];ov=iou_matrix([pred],d[:,:4])[0];other=np.delete(ov,k);wh=np.maximum(s['box'][2:]-s['box'][:2],1e-6);dc=((d[k,:2]+d[k,2:4])/2-(pred[:2]+pred[2:])/2)/wh;g=gallery.get(tid);ema=float(g[0]@v[k]) if g else None;last=float(g[1]@v[k]) if g else None;competitors=[otherid for otherid,bb in t.trace_predictions.items() if otherid!=tid and float(iou_matrix([bb],d[[k],:4])[0,0])>=.5];r=results[case['case']]
    rows.append(dict(case=case['case'],seed=seed,sequence=seq,original_frame=case['original_frame'],rejection=case['rejection'],source_tier=case['source_tier'],gap=case['missing_gap'],score=case['det_score'],predicted_IoU=float(ov[k]),last_box_IoU=float(iou_matrix([s['box']],d[[k],:4])[0,0]),IoU_margin_vs_other_detections=float(ov[k]-max(other,default=0)),normalized_center_distance=float(np.linalg.norm(dc)),EMA_cosine=ema,last_high_cosine=last,gallery_age=f-g[2] if g else None,source_observations=len(s['history']),last_score=float(s['history'][-1][2]),competing_predicted_tracks=len(competitors),requested_goal=r['requested_goal'],full_quality_goal=r['full_quality_goal'],FN_delta=r['FN_delta'],IDSW_delta=r['IDSW_delta'],FP_delta=r['FP_delta'],Frag_delta=r['Frag_delta'],IDF1_delta=r['IDF1_delta'],HOTA_delta=r['HOTA_delta']))
 c.write(OUT/'past_current_features_and_outcomes.csv',rows);assert len(rows)==len(cases);print('EXPORTED',len(rows),'past/current-only feature rows',flush=True)
if __name__=='__main__':main()
