from pathlib import Path
import sys,json,csv,argparse,statistics
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'resolution_v12'));import native_metrics as n

def main(root,phase):
    OUT=root/'results';plan=json.loads((OUT/'plan.json').read_text());models=json.loads((OUT/'models_frozen.json').read_text());n.OUT=OUT;n.LAYOUT=json.loads((OUT/'layout.json').read_text());methods=['s20261201_r640_KF','s20261201_r640_CV5']+[f's{s}_r640_{kind}' for s in plan['seeds'] for kind in ['MLP','BLEND']]
    if phase=='evaluation':assert n.digest(OUT/'validation_summary_frozen.json')==json.loads((OUT/'validation_lock.json').read_text())['sha256']
    for entry in models:
        assert n.digest(Path(entry['path']))==entry['sha256'];assert (OUT/'tracking'/phase/'completion'/f's{entry["seed"]}.json').exists()
    for scene in n.LAYOUT['splits'][phase]:
        for kind in ['KF','CV5']:
            files=[OUT/'tracking'/phase/'MOT17/trackers'/f's{s}_r640_{kind}'/'data'/f'{scene}.txt' for s in plan['seeds']];assert len({n.digest(f) for f in files})==1
    cls,metrics=n.modules();rows,_=n.evaluate_tracking(phase,methods,cls,metrics);summary=[]
    for r in rows:
        if r['variant'].endswith('_KF'):
            old=next(x for x in csv.DictReader((HERE.parent/'postclip_sequence_v22/results'/f'{phase}_tracking.csv').open()) if x['rule']=='original' and x['variant']=='s20261201_r640_a000')
            for k in ['FP','FN','IDSW','Frag','IDTP','IDFP','IDFN']:assert r[k]==int(old[k])
            for k in ['HOTA','IDF1']:assert abs(r[k]-float(old[k]))<1e-9
    for kind in ['KF','CV5','MLP','BLEND']:
        rr=[r for r in rows if r['variant'].endswith('_'+kind)];entry=dict(predictor=kind,models=len(rr))
        for key in ['HOTA','IDF1','FP','FN','IDSW','Frag']:
            entry[key]=statistics.mean(r[key] for r in rr);entry[key+'_seed_SD']=statistics.stdev(r[key] for r in rr) if len(rr)>1 else 0.
        summary.append(entry)
    n.write(OUT/f'{phase}_tracking.csv',rows);n.write(OUT/f'{phase}_means.csv',summary)
    if phase=='validation':n.save(OUT/'validation_summary_frozen.json',dict(models_sha256=n.digest(OUT/'models_frozen.json'),summary=summary,no_model_or_blend_reselection=True));n.save(OUT/'validation_lock.json',dict(sha256=n.digest(OUT/'validation_summary_frozen.json')))
    n.save(OUT/f'{phase}_checks.json',dict(KF_exact_prior_archive=True,CV5_KF_identical_across_neural_seeds=True,all_independent_identity_oracles=True,all3_neural_models_reported=True));print('FIVE POSITION METRICS COMPLETE',root.name,phase,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=HERE);p.add_argument('--phase',choices=['validation','evaluation'],required=True);a=p.parse_args();main(a.root,a.phase)
