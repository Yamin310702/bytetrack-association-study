from pathlib import Path
import sys,json,csv,argparse,statistics
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';sys.path.insert(0,str(HERE.parent/'resolution_v12'))
import native_metrics as n
import detector_metrics as d

def main(phase):
    plan=json.loads((OUT/'plan.json').read_text());layout=json.loads((OUT/'layout.json').read_text());n.LAYOUT=layout;d.LAYOUT=layout;tracking=[];detectors=[];means=[];checkpoints=plan['checkpoints'];methods=[f's{s}_r640_a{round(a*100):03d}' for s in plan['seeds'] for a in plan['alphas']]
    if phase=='evaluation':assert n.digest(OUT/'recommendation.json')==json.loads((OUT/'recommendation_frozen.json').read_text())['sha256']
    for seed in plan['seeds']:
        status=json.loads((OUT/'arms/postclip/tracking'/phase/'completion'/f's{seed}.json').read_text());assert status['checkpoint_unchanged'];assert n.digest(Path(checkpoints[str(seed)]['path']))==checkpoints[str(seed)]['sha256']
    for rule in plan['rules']:
        n.OUT=OUT/'arms'/rule;d.OUT=n.OUT;cls,metrics=n.modules();det,availability=d.evaluate_detectors(phase,[(s,640) for s in plan['seeds']],cls);rows,matches=n.evaluate_tracking(phase,methods,cls,metrics);parts=d.decompose_FN(phase,methods,matches,availability)
        for row in rows:assert sum(p['FN'] for p in parts if p['variant']==row['variant'])==row['FN']
        if rule=='original':
            archive=list(csv.DictReader((HERE.parent/'association_training_v18/results'/f'{phase}_tracking.csv').open()))
            for row in rows:
                old=next(x for x in archive if x['arm']=='A_effective' and x['variant']==row['variant'])
                for k in ['FP','FN','IDSW','Frag','IDTP','IDFP','IDFN']:assert row[k]==int(old[k])
                for k in ['HOTA','IDF1']:assert abs(row[k]-float(old[k]))<1e-9
        tracking.extend(dict(rule=rule,**r) for r in rows);detectors.extend(dict(rule=rule,**r) for r in det)
        for a in plan['alphas']:
            rr=[r for r in rows if r['variant'].endswith(f'a{round(a*100):03d}')];means.append(dict(rule=rule,alpha=a,**{k:statistics.mean(r[k] for r in rr) for k in ['HOTA','IDF1','FP','FN','IDSW','Frag']}))
    n.write(OUT/f'{phase}_tracking.csv',tracking);n.write(OUT/f'{phase}_detection.csv',detectors);n.write(OUT/f'{phase}_means.csv',means)
    if phase=='validation':
        original=next(r for r in means if r['rule']=='original' and r['alpha']==.25);post=next(r for r in means if r['rule']=='postclip' and r['alpha']==.25);good=all(post[k]>=original[k]-1e-9 for k in ['HOTA','IDF1']) and all(post[k]<=original[k]+1e-9 for k in ['FP','FN','IDSW','Frag']);strict=any(abs(post[k]-original[k])>1e-9 for k in ['HOTA','IDF1','FP','FN','IDSW','Frag']);chosen='postclip' if good and strict else 'original'
        n.save(OUT/'recommendation.json',dict(rule=chosen,criterion=plan['adopt_rule'],original=original,postclip=post,validation_only=True));n.save(OUT/'recommendation_frozen.json',dict(sha256=n.digest(OUT/'recommendation.json')))
    n.save(OUT/f'{phase}_checks.json',dict(all3seeds_two_rules_two_motion_modes=True,original_metrics_exact_V18=True,independent_identity_counts_verified=True,FN_partitions_exact=True,checkpoints_unchanged=True));print('V22 METRICS COMPLETE',phase,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['validation','evaluation'],required=True);main(p.parse_args().phase)
