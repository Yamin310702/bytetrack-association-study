"""Current validation FN partition using existing raw .1detections,not test data."""
import config_res as c
from box_metrics import iou
import csv,json,numpy as np

def main():
    c.OUT.mkdir(parents=True,exist_ok=True)
    root=c.V11/'results/tracking/validation';matches=list(csv.DictReader((root/'CLEAR_matches.csv').open()));metrics=list(csv.DictReader((root/'metrics.csv').open()));rows=[]
    for seed in c.SEEDS:
        method=f'expanded_ES_s{seed}_g{round(c.GAMMAS[seed]*100):03d}'
        matched={(r['sequence'],int(r['frame']),int(r['gt_id'])) for r in matches if r['variant']==method}
        for scene,info in c.split('validation').items():
            gt=np.loadtxt(c.ROOT/'detector_pipeline_swap/results/common_gt'/scene/'gt/gt.txt',delimiter=',',ndmin=2)
            gt=gt[(gt[:,6]!=0)&(gt[:,7]==1)&(gt[:,4]>0)&(gt[:,5]>0)]
            z=np.load(root/'detections'/f'expanded_ES_s{seed}'/f'{scene}.npz');boxes=z['boxes'];offsets=z['offsets'];counts=dict(FN=0,no_raw_candidate=0,raw_candidate_present=0,total_GT=0,GT_with_raw_candidate=0,small_height_FN=0)
            for f in range(1,info['validation_frames']+1):
                r=gt[gt[:,0]==f];b=r[:,2:6].copy();b[:,2:]+=b[:,:2];det=boxes[offsets[f-1]:offsets[f]]
                ov=iou(b,det[:,:4]);has=(ov>=.5).any(1);counts['total_GT']+=len(r);counts['GT_with_raw_candidate']+=int(has.sum())
                for row,candidate in zip(r,has):
                    if (scene,f,int(row[1])) in matched:continue
                    counts['FN']+=1;counts['raw_candidate_present' if candidate else 'no_raw_candidate']+=1
                    counts['small_height_FN']+=int(row[5]<64)
            native=next(r for r in metrics if r['sequence']==scene and r['variant']==method)
            assert counts['FN']==int(native['FN']) and counts['no_raw_candidate']+counts['raw_candidate_present']==counts['FN']
            rows.append(dict(seed=seed,scene=scene,**counts,no_raw_candidate_pct=100*counts['no_raw_candidate']/counts['FN']))
    c.write(c.OUT/'initial_320_FN_audit.csv',rows)
    totals={k:sum(r[k] for r in rows) for k in ['FN','no_raw_candidate','raw_candidate_present','total_GT','GT_with_raw_candidate']}
    c.save(c.OUT/'initial_320_FN_audit.json',dict(**totals,raw_candidate_absence_share=totals['no_raw_candidate']/totals['FN'],
        validation_only=True,partition_matches_native_FN=True,raw_box_presence_is_upper_bound_not_automatically_recoverable=True,
        caveat='RawpostNMS.1boxes before MOT distractor removal;one box can cover multiple GT. Box-present FN is not proof of fixable tracker error.'))
    print(totals,'NOBOX_SHARE',totals['no_raw_candidate']/totals['FN'],flush=True)
if __name__=='__main__':main()
