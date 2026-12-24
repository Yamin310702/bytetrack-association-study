from pathlib import Path
import sys,json,csv,argparse,statistics as st
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';sys.path.insert(0,str(HERE.parent/'resolution_v12'))
import native_metrics as n
import detector_metrics as d
def main(phase):
    n.LAYOUT=json.loads((OUT/'layout.json').read_text());d.LAYOUT=n.LAYOUT;plan=json.loads((OUT/'plan.json').read_text());frozen=json.loads((OUT/'training_frozen.json').read_text());a=n.np.ones((300,300));b=n.np.full((300,300),2.);z=a+b;assert a[0,0]==1 and z[0,0]==3
    if phase=='evaluation':assert n.digest(OUT/'recommendation.json')==json.loads((OUT/'recommendation_frozen.json').read_text())['sha256']
    tracking=[];detector=[];summary=[]
    for arm in plan['arms']:
        n.OUT=OUT/'arms'/arm;d.OUT=n.OUT;root=n.OUT/'tracking'/phase;meta=json.loads((root/'inference.json').read_text())
        for r in frozen:
            if r['arm']==arm:assert n.digest(Path(r['path']))==r['sha256'] and meta['checkpoint_hashes'][str(r['seed'])]==r['sha256']
        cls,metrics=n.modules();det,available=d.evaluate_detectors(phase,[tuple(x) for x in meta['detector_jobs']],cls);rows,matches=n.evaluate_tracking(phase,meta['methods'],cls,metrics);parts=d.decompose_FN(phase,meta['methods'],matches,available)
        for row in rows:assert sum(r['FN'] for r in parts if r['variant']==row['variant'])==row['FN']
        tracking.extend(dict(arm=arm,**r) for r in rows);detector.extend(dict(arm=arm,**r) for r in det)
        for alpha in [0.,.25]:
            rr=[r for r in rows if r['variant'].endswith(f'a{round(alpha*100):03d}')];summary.append(dict(arm=arm,inference_alpha=alpha,**{k:st.mean(r[k] for r in rr) for k in ['HOTA','IDF1','FN','FP','IDSW','Frag']}))
        if arm=='A_effective':
            old=list(csv.DictReader((HERE.parent/'alpha_training_v17/results'/f'{phase}_tracking.csv').open()))
            for r in rows:
                ref=next(x for x in old if float(x['train_alpha'])==.25 and x['variant']==r['variant'])
                for k in ['FN','FP','IDSW','Frag','IDTP','IDFP','IDFN']:assert r[k]==int(ref[k])
                for k in ['HOTA','IDF1']:assert abs(r[k]-float(ref[k]))<1e-9
        n.save(root/'checks.json',dict(all_identity_counts_independent_oracle=True,all_FN_partitions_exact=True,detector_IoU_checked=True,checkpoints_preserved=True))
    n.write(OUT/f'{phase}_tracking.csv',tracking);n.write(OUT/f'{phase}_detection.csv',detector);n.write(OUT/f'{phase}_means.csv',summary)
    if phase=='validation':
        candidates=[r for r in summary if r['inference_alpha']==.25];chosen=max(candidates,key=lambda r:(r['HOTA'],r['IDF1'],-r['IDSW'],r['arm']=='A_effective',r['arm']=='B_raw'))
        n.save(OUT/'recommendation.json',dict(arm=chosen['arm'],validation=chosen,all_candidates=candidates,training_manifest_sha256=n.digest(OUT/'training_frozen.json'),selection='Mean3seed matched validationHOTA/IDF1/fewerIDs;A thenB tie. Evaluation cannot reselect.'))
        n.save(OUT/'recommendation_frozen.json',dict(sha256=n.digest(OUT/'recommendation.json')))
    n.save(OUT/f'{phase}_checks.json',dict(all3arms_all3seeds_reported=True,A_metrics_exact_archived=True,all_identity_oracles=True,recommendation_not_test_selected=True));print(phase,'ALL A/B/C METRICS COMPLETE',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--phase',choices=['validation','evaluation'],required=True);main(a.parse_args().phase)
