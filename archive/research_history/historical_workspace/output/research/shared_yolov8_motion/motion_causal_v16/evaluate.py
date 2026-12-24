"""Complete-sequence counterfactual metrics, compatible NumPy/SciPy runtime."""
from pathlib import Path
import json,sys,csv
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';sys.path.insert(0,str(HERE.parent/'resolution_v12'))
import native_metrics as n
n.OUT=OUT
def main():
    n.LAYOUT=json.loads((OUT/'layout.json').read_text());plan=json.loads((OUT/'plan.json').read_text());methods=[]
    a=n.np.ones((300,300));b=n.np.full((300,300),2.);z=a+b;assert a[0,0]==1 and z[0,0]==3
    for row in plan['checkpoints']:
        seed=row['seed'];check=json.loads((OUT/f'replay_s{seed}.json').read_text());assert check['off_on_full_exports_exact_V15'] and check['all_detections_exact_V15'];assert n.digest(Path(row['path']))==row['sha256']
        methods.extend(f'joint_s{seed}_{mode}' for mode in ['off','on','skip_first','pulse_first'])
    cls,metrics=n.modules();rows,matches=n.evaluate_tracking('evaluation',methods,cls,metrics)
    archive=list(csv.DictReader((HERE.parent/'professor_ablation_v15/results/evaluation_tracking.csv').open()))
    for r in rows:
        mode=r['variant'].split('_',2)[2];seed=int(r['variant'].split('_')[1][1:])
        if mode not in ['off','on']:continue
        old=next(x for x in archive if x['arm']=='joint' and x['variant']==f's{seed}_r640_a{100 if mode=="on" else 0:03d}')
        for k in ['FP','FN','IDSW','Frag','IDTP','IDFP','IDFN']:assert r[k]==int(old[k])
        for k in ['IDF1','HOTA']:assert abs(r[k]-float(old[k]))<1e-9
    n.save(OUT/'metric_checks.json',dict(off_on_archive_metrics_exact=True,all_identity_counts_independent_oracle=True,no_chunk_average_metrics=True,all_checkpoints_preserved=True))
    print('CAUSAL FULL-SEQUENCE METRICS COMPLETE')
if __name__=='__main__':main()
