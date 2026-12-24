"""Detection-score history for FN cases; descriptive follow-up, no policy intervention."""
import common as c
import numpy as np,json,csv,collections
from assignment import iou_matrix
def main():
 p=c.prepare()
 with (c.OUT/'FN_cases.csv').open() as h:cases={(int(r['seed']),r['sequence'],int(r['frame']),int(r['gt_id'])):r for r in csv.DictReader(h)}
 rows=[]
 for e in p['inputs']:
  with np.load(e['cache']) as a:z={k:a[k] for k in ['boxes','offsets']}
  with np.load(c.OUT/'native'/f's{e["seed"]}'/f'{e["sequence"]}.npz') as a:n={k:a[k] for k in a.files}
  assert str(n['bbox_format'])=='xyxy';hist={}
  for f in range(1,e['info']['validation_frames']+1):
   a,b=n['gt_offsets'][f-1:f+1];lo,hi=z['offsets'][f-1:f+1];d=z['boxes'][lo:hi];ov=iou_matrix(n['gt_boxes'][a:b],d[:,:4])
   for i,gid in enumerate(n['gt_ids'][a:b]):
    gid=int(gid);h=hist.setdefault(gid,dict(first_frame=f,max_score=0.,last_high_frame=None,high_frames=0,supported_frames=0));scores=d[ov[i]>=.5,4];current=float(scores.max()) if len(scores) else 0.;h['max_score']=max(h['max_score'],current)
    if current>=.1:h['supported_frames']+=1
    if current>=.6:h['last_high_frame']=f;h['high_frames']+=1
    key=(e['seed'],e['sequence'],f,gid)
    if key in cases:rows.append(dict(seed=e['seed'],sequence=e['sequence'],frame=f,gt_id=gid,category=cases[key]['category'],current_max_geometric_score=current,max_geometric_score_so_far=h['max_score'],ever_high_geometric_box=h['last_high_frame'] is not None,last_high_frame=h['last_high_frame'],high_support_frames=h['high_frames'],ordinary_support_frames=h['supported_frames'],GT_first_valid_frame=h['first_frame']))
 c.write(c.OUT/'activation_history.csv',rows);subset=[r for r in rows if r['category']=='low_score_no_verified_source'];summary=dict(FN_rows=len(rows),low_score_no_verified_source_cases=len(subset),among_these_never_had_geometric_high_detection=sum(not r['ever_high_geometric_box'] for r in subset),among_these_had_earlier_geometric_high_detection=sum(r['ever_high_geometric_box'] for r in subset),definition='History starts at analysiswindowboundary,IoU>=.5anybox,score>=.6. Geometric high boxdoesnotprove cleanidentity source; never-high evidenceiswindow-local,notwholevideo lifetime.',no_tracking_policy_changes=True,descriptive_followup_after_primary_counts=True);c.save(c.OUT/'activation_summary.json',summary);print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
