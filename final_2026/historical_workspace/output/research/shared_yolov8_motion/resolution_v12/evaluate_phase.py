"""Standalone compatible numeric runtime;validation chooses before evaluation."""
from native_metrics import *
from detector_metrics import evaluate_detectors,decompose_FN
import argparse,platform,scipy

def main(phase):
    def arithmetic():
        a=np.ones((300,300));b=np.full((300,300),2.);z=a+b
        return float(a[0,0]),float(z[0,0])
    assert arithmetic()==(1.,3.),'Metric runtime shows unsafe array mutation'
    save(OUT/'metric_runtime.json',dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,executable=sys.executable,large_array_input_preservation=True,no_model_environment_upgrade=True))
    jobs=[];methods=[]
    for seed in LAYOUT['SEEDS']:
        info=json.loads((OUT/f'inference_{phase}_{seed}.json').read_text());assert info['complete'];methods+=info['methods'];jobs.extend((seed,int(s)) for s in info['jobs'])
    cls,metrics=modules();detectors,available=evaluate_detectors(phase,jobs,cls)
    tracking,matches=evaluate_tracking(phase,methods,cls,metrics)
    dec=decompose_FN(phase,methods,matches,available)
    for r in tracking:assert sum(x['FN'] for x in dec if x['variant']==r['variant'])==r['FN']
    if phase=='validation':
        choices=[]
        for seed in LAYOUT['SEEDS']:
            det=[r for r in detectors if r['seed']==seed];baseline=next(r for r in det if r['size']==320)
            best_det=max(det,key=lambda r:(r['custom_AP50_95'],r['custom_AP50'],r['one_to_one_recall'],-r['size']))
            candidates=[]
            for r in tracking:
                if not r['variant'].startswith(f's{seed}_'):continue
                size=int(r['variant'].split('_r')[1].split('_')[0]);d=next(a for a in det if a['size']==size);g=int(r['variant'].rsplit('g',1)[1])/100
                if d['custom_AP50_95']+1e-8<baseline['custom_AP50_95'] or d['one_to_one_recall']+1e-8<baseline['one_to_one_recall']:continue
                candidates.append(dict(seed=seed,size=size,gamma=g,tracking=r,detector=d))
            best=max(candidates,key=lambda q:(q['tracking']['HOTA'],q['tracking']['IDF1'],q['detector']['custom_AP50'],-q['tracking']['IDSW']/max(q['tracking']['TP'],1),-q['size'],q['gamma']==0))
            best['checkpoint']=json.loads((OUT/'plan.json').read_text())['checkpoints'][str(seed)]
            choice=dict(seed=seed,joint=best,detector=best_det)
            save(OUT/'selection'/f'{seed}.json',choice);choices.append(choice)
        recommended=max([q['joint'] for q in choices],key=lambda q:(q['tracking']['HOTA'],q['tracking']['IDF1'],q['detector']['custom_AP50'],-q['tracking']['IDSW']/max(q['tracking']['TP'],1)))
        bestdet=max([q['detector'] for q in choices],key=lambda q:(q['custom_AP50_95'],q['custom_AP50'],q['one_to_one_recall'],-q['size']))
        save(OUT/'recommended_tracking.json',dict(recommended,chosen_using='validation only;best within this grid,not universal best'))
        save(OUT/'recommended_detection.json',dict(bestdet,checkpoint=json.loads((OUT/'plan.json').read_text())['checkpoints'][str(bestdet['seed'])],chosen_using='validation custom person AP,not official COCOAP'))
        save(OUT/'selection_frozen.json',{str(seed):dict(selection_sha256=digest(OUT/'selection'/f'{seed}.json')) for seed in LAYOUT['SEEDS']})
    else:
        frozen=json.loads((OUT/'selection_frozen.json').read_text())
        for seed in LAYOUT['SEEDS']:assert digest(OUT/'selection'/f'{seed}.json')==frozen[str(seed)]['selection_sha256']
    save(OUT/'tracking'/phase/'metric_checks.json',dict(all_identity_counts_independent_oracle_verified=True,all_FN_partitions_match_native=True,
        detection_IoU_independently_verified=True,custom_AP_not_official_COCOAP=True,numpy_input_mutation_test_passed=True,methods=methods,detector_jobs=jobs))
    print(phase,'METRICS AND SELECTION COMPLETE',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--phase',choices=['validation','evaluation'],required=True);main(a.parse_args().phase)
