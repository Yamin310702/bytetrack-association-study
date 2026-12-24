"""Metrics only: compatible numeric runtime, no Torch imports."""
from pathlib import Path
import sys,json,csv,argparse
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';sys.path.insert(0,str(HERE.parent/'resolution_v12'))
import native_metrics as n
n.OUT=OUT
def main(phase):
    n.LAYOUT=json.loads((OUT/'layout.json').read_text());a=n.np.ones((300,300));b=n.np.full((300,300),2.);z=a+b;assert a[0,0]==1 and z[0,0]==3
    manifest=json.loads((OUT/'tracking'/phase/'inference.json').read_text());cls,metrics=n.modules();rows,matches=n.evaluate_tracking(phase,manifest['methods'],cls,metrics)
    old=list(csv.DictReader((HERE.parent/'resolution_v12/results/tracking'/phase/'combined_metrics.csv').open()));ref=next(r for r in old if r['variant']=='s20261202_r640_g020');base=next(r for r in rows if r['variant']=='baseline')
    for k in ['FN','FP','IDSW','Frag','IDTP','IDFP','IDFN']:assert base[k]==int(ref[k])
    for k in ['IDF1','HOTA']:assert abs(base[k]-float(ref[k]))<1e-9
    frozen=json.loads((OUT/'checkpoints_frozen.json').read_text());assert frozen==manifest['all_matching_hashes']
    for name,sha in frozen.items():assert n.digest(OUT/'models'/name/'best.pt')==sha
    coverage=list(csv.DictReader((HERE.parent/'resolution_v12/results/tracking'/phase/'detection_coverage.csv').open()))
    coverage=[r for r in coverage if int(r['seed'])==20261202 and int(r['size'])==640];parts=[]
    for method in manifest['methods']:
        hit={(r['sequence'],r['frame'],r['gt_id']) for r in matches if r['variant']==method}
        missed=[r for r in coverage if (r['scene'],int(r['frame']),int(r['gt_id'])) not in hit]
        parts.append(dict(variant=method,FN=len(missed),no_raw_box=sum(r['raw_candidate']=='False' for r in missed),raw_box_present=sum(r['raw_candidate']=='True' for r in missed)))
        assert len(missed)==next(r['FN'] for r in rows if r['variant']==method)
    n.write(OUT/'tracking'/phase/'FN_decomposition.csv',parts)
    n.save(OUT/'tracking'/phase/'checks.json',dict(baseline_native_metrics_exact_V12=True,independent_identity_oracle_all_methods=True,all_matching_checkpoint_hashes_preserved=True,all_detections_fixed=True,GT_inference=False))
    print(phase,'METRICS COMPLETE',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['validation','evaluation'],required=True);p.add_argument('--decoder-control',action='store_true');a=p.parse_args()
    if a.decoder_control:OUT=HERE/'results_decoder_control';n.OUT=OUT
    main(a.phase)
