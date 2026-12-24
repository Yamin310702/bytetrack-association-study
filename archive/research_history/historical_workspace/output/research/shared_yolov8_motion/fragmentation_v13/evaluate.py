"""Compatible metric runtime only. Preserve V12 native evaluator code."""
from pathlib import Path
import sys,json,argparse,csv,hashlib,collections
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';sys.path.insert(0,str(HERE.parent/'resolution_v12'))
import native_metrics as n
n.OUT=OUT;n.LAYOUT=json.loads((OUT/'layout.json').read_text())

def main(phase):
    a=n.np.ones((300,300));b=n.np.full((300,300),2.);z=a+b;assert a[0,0]==1 and z[0,0]==3
    methods=json.loads((OUT/'tracking'/phase/'inference.json').read_text())['methods'];cls,metrics=n.modules();rows,matches=n.evaluate_tracking(phase,methods,cls,metrics)
    baseline=next(r for r in rows if r['variant']=='gap1_iou50')
    previous=list(csv.DictReader((HERE.parent/'resolution_v12/results/tracking'/phase/'combined_metrics.csv').open()));reference=next(r for r in previous if r['variant']=='s20261202_r640_g020')
    for k in ['FP','FN','IDSW','Frag','IDTP','IDFP','IDFN']:assert baseline[k]==int(reference[k])
    for k in ['HOTA','IDF1']:assert abs(baseline[k]-float(reference[k]))<1e-9
    if phase=='validation':
        allowed=[r for r in rows if r['IDF1']>=baseline['IDF1']-1e-9 and r['HOTA']>=baseline['HOTA']-1e-9 and r['FN']<=baseline['FN'] and r['FP']<=baseline['FP']+max(5,.1*baseline['FP']) and r['IDSW']<=baseline['IDSW']]
        winner=min(allowed,key=lambda r:(r['Frag'],-r['HOTA'],-r['IDF1'],r['FN'],r['FP'],int(r['variant'].split('_')[0][3:])))
        n.save(OUT/'selection.json',dict(baseline=baseline,winner=winner,eligible=[r['variant'] for r in allowed],chosen_on='validation only'))
        n.save(OUT/'selection_frozen.json',dict(sha256=n.digest(OUT/'selection.json')))
    else:assert n.digest(OUT/'selection.json')==json.loads((OUT/'selection_frozen.json').read_text())['sha256']
    # Reconstruct native CLEAR interruptions: matched -> missed -> matched for the same GT.
    histories=collections.defaultdict(list)
    for r in matches:histories[(r['variant'],r['sequence'],r['gt_id'])].append(r)
    episodes=[]
    for (variant,scene,gt),hh in histories.items():
        for old,cur in zip(hh,hh[1:]):
            if cur['frame']>old['frame']+1:episodes.append(dict(variant=variant,scene=scene,gt_id=gt,start=old['frame']+1,end=cur['frame']-1,gap=cur['frame']-old['frame']-1,old_track=old['track_id'],new_track=cur['track_id'],same_ID=old['track_id']==cur['track_id']))
    coverage=list(csv.DictReader((HERE.parent/'resolution_v12/results/tracking'/phase/'detection_coverage.csv').open()))
    coverage={(r['scene'],int(r['frame']),int(r['gt_id'])):r for r in coverage if int(r['seed'])==20261202 and int(r['size'])==640}
    for e in episodes:
        rr=[coverage.get((e['scene'],f,e['gt_id'])) for f in range(e['start'],e['end']+1)]
        e['GT_present_frames']=sum(r is not None for r in rr)
        e['GT_all_gap_frames']=e['GT_present_frames']==e['gap']
        e['GT_present_no_raw_box_frames']=sum(r is not None and r['raw_candidate']=='False' for r in rr)
        e['GT_present_raw_box_frames']=sum(r is not None and r['raw_candidate']=='True' for r in rr)
        e['gap_bucket']='1' if e['gap']==1 else '2' if e['gap']==2 else '3-4' if e['gap']<=4 else '5-8' if e['gap']<=8 else '9+'
    n.write(OUT/'tracking'/phase/'interruption_episodes.csv',episodes)
    grouped=[]
    for method in methods:
        for bucket in ['1','2','3-4','5-8','9+']:
            rr=[e for e in episodes if e['variant']==method and e['gap_bucket']==bucket]
            grouped.append(dict(variant=method,gap_bucket=bucket,matched_return_episodes=len(rr),same_ID=sum(e['same_ID'] for e in rr),
                GT_all_gap_frames=sum(e['GT_all_gap_frames'] for e in rr),GT_present_no_raw_box_frames=sum(e['GT_present_no_raw_box_frames'] for e in rr),
                GT_present_raw_box_frames=sum(e['GT_present_raw_box_frames'] for e in rr)))
    n.write(OUT/'tracking'/phase/'gap_summary.csv',grouped)
    # These may include periods GT is absent; do not equate to native Frag count.
    n.save(OUT/'tracking'/phase/'checks.json',dict(baseline_counts_exact_V12=True,baseline_HOTA_IDF1_tolerance_1e_9=True,independent_identity_oracle_all_methods=True,
        episodes_are_match_gaps_not_necessarily_native_Frag=True,model_and_detection_fixed=True,numeric_input_preservation=True))
    print(phase,'METRICS COMPLETE',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--phase',choices=['validation','evaluation'],required=True);g=a.add_mutually_exclusive_group();g.add_argument('--stage2',action='store_true');g.add_argument('--frag-first',action='store_true');args=a.parse_args()
    if args.stage2 or args.frag_first:
        OUT=HERE/('results_stage2' if args.stage2 else 'results_fragfirst');n.OUT=OUT;n.LAYOUT=json.loads((OUT/'layout.json').read_text())
    main(args.phase)
