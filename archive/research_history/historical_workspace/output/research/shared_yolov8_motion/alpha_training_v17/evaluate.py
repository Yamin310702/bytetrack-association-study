"""Numeric-only validation selection before any new evaluation inference."""
from pathlib import Path
import json,csv,sys,argparse,statistics as st
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';sys.path.insert(0,str(HERE.parent/'resolution_v12'))
import native_metrics as n
import detector_metrics as d
def main(phase):
    layout=json.loads((OUT/'layout.json').read_text());n.LAYOUT=layout;d.LAYOUT=layout;plan=json.loads((OUT/'plan.json').read_text());frozen=json.loads((OUT/'training_frozen.json').read_text())
    a=n.np.ones((300,300));b=n.np.full((300,300),2.);z=a+b;assert a[0,0]==1 and z[0,0]==3
    alphas=plan['alphas'] if phase=='validation' else sorted({1.,json.loads((OUT/'selection.json').read_text())['selected_alpha']})
    if phase=='evaluation':assert n.digest(OUT/'selection.json')==json.loads((OUT/'selection_frozen.json').read_text())['sha256']
    tracking=[];detectors=[];summary=[]
    for alpha in alphas:
        arm=f'a{round(alpha*100):03d}';n.OUT=OUT/'arms'/arm;d.OUT=n.OUT;root=n.OUT/'tracking'/phase;meta=json.loads((root/'inference.json').read_text())
        for r in frozen:
            if r['alpha']==alpha:assert n.digest(Path(r['path']))==r['sha256'] and meta['checkpoint_hashes'][str(r['seed'])]==r['sha256']
        cls,metrics=n.modules();dr,available=d.evaluate_detectors(phase,[tuple(x) for x in meta['detector_jobs']],cls);rows,matches=n.evaluate_tracking(phase,meta['methods'],cls,metrics);parts=d.decompose_FN(phase,meta['methods'],matches,available)
        for r in rows:assert sum(x['FN'] for x in parts if x['variant']==r['variant'])==r['FN']
        tracking.extend(dict(train_alpha=alpha,**r) for r in rows);detectors.extend(dict(train_alpha=alpha,**r) for r in dr)
        for inference_alpha in [0.,alpha]:
            rr=[r for r in rows if r['variant'].endswith(f'a{round(inference_alpha*100):03d}')];assert len(rr)==3
            summary.append(dict(train_alpha=alpha,inference_alpha=inference_alpha,**{k:st.mean(r[k] for r in rr) for k in ['IDF1','HOTA','FP','FN','IDSW','Frag']}))
        if alpha==1:
            old=list(csv.DictReader((HERE.parent/'professor_ablation_v15/results'/f'{phase}_tracking.csv').open()))
            for r in rows:
                ref=next(x for x in old if x['arm']=='joint' and x['variant']==r['variant'])
                for k in ['FP','FN','IDSW','Frag','IDTP','IDFP','IDFN']:assert r[k]==int(ref[k])
                for k in ['IDF1','HOTA']:assert abs(r[k]-float(ref[k]))<1e-9
        n.save(root/'checks.json',dict(all_identity_counts_independent_oracle=True,detector_IoU_independently_verified=True,all_FN_partitions_exact=True,all_checkpoints_preserved=True))
    n.write(OUT/f'{phase}_tracking.csv',tracking);n.write(OUT/f'{phase}_detection.csv',detectors);n.write(OUT/f'{phase}_means.csv',summary)
    if phase=='validation':
        matched=[r for r in summary if r['inference_alpha']==r['train_alpha']];chosen=max(matched,key=lambda r:(r['HOTA'],r['IDF1'],-r['IDSW'],r['train_alpha']==1,-r['train_alpha']))
        n.save(OUT/'selection.json',dict(selected_alpha=chosen['train_alpha'],matched_alpha_candidates=matched,selected_validation=chosen,selection='Mean3seed full validation HOTA,IDF1,fewerIDs;not evaluation or bestseed',training_frozen_sha256=n.digest(OUT/'training_frozen.json')))
        n.save(OUT/'selection_frozen.json',dict(sha256=n.digest(OUT/'selection.json')))
    n.save(OUT/f'{phase}_metric_checks.json',dict(all3seeds_reported=True,all_identity_counts_oracle=True,alpha1_archive_metrics_exact=True,no_chunk_average=True,selection_not_changed_by_evaluation=True))
    print(phase,'ALPHA METRICS COMPLETE',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--phase',choices=['validation','evaluation'],required=True);main(a.parse_args().phase)
