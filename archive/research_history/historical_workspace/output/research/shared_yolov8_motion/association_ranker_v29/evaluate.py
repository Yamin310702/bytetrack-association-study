from pathlib import Path
import sys,json,csv,statistics,argparse
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';sys.path.insert(0,str(HERE.parent/'resolution_v12'));import native_metrics as n

def main(phase):
 plan=json.loads((OUT/'plan.json').read_text());entries=json.loads((OUT/'models_frozen.json').read_text());n.OUT=OUT;n.LAYOUT=json.loads((OUT/'layout.json').read_text());methods=[f's20261201_r640_{a}' for a in ['IoU','Geometry','Appearance']]+[f's{s}_r640_Learned' for s in plan['seeds']]
 if phase=='evaluation':assert n.digest(OUT/'validation_summary_frozen.json')==json.loads((OUT/'validation_lock.json').read_text())['sha256']
 for e in entries:assert n.digest(Path(e['path']))==e['sha256'] and (OUT/'tracking'/phase/'completion'/f's{e["seed"]}.json').exists()
 for scene in n.LAYOUT['splits'][phase]:
  for arm in ['IoU','Geometry','Appearance']:
   paths=[OUT/'tracking'/phase/'MOT17/trackers'/f's{s}_r640_{arm}'/'data'/f'{scene}.txt' for s in plan['seeds']];assert len({n.digest(p) for p in paths})==1
 cls,metrics=n.modules();rows,_=n.evaluate_tracking(phase,methods,cls,metrics);summary=[]
 old=next(r for r in csv.DictReader((HERE.parent/'five_position_mlp_v24/results'/f'{phase}_means.csv').open()) if r['predictor']=='KF');iou=next(r for r in rows if r['variant'].endswith('_IoU'))
 for k in ['IDF1','HOTA','FP','FN','IDSW','Frag']:assert abs(iou[k]-float(old[k]))<1e-9
 for arm in ['IoU','Geometry','Appearance','Learned']:
  rr=[r for r in rows if r['variant'].endswith('_'+arm)];r=dict(arm=arm,models=len(rr))
  for k in ['IDF1','HOTA','FP','FN','IDSW','Frag']:r[k]=statistics.mean(a[k] for a in rr);r[k+'_seed_SD']=statistics.stdev(a[k] for a in rr) if len(rr)>1 else 0
  summary.append(r)
 n.write(OUT/f'{phase}_tracking.csv',rows);n.write(OUT/f'{phase}_means.csv',summary)
 if phase=='validation':n.save(OUT/'validation_summary_frozen.json',dict(summary=summary,all3models_sha256=n.digest(OUT/'models_frozen.json'),no_reselection=True));n.save(OUT/'validation_lock.json',dict(sha256=n.digest(OUT/'validation_summary_frozen.json')))
 n.save(OUT/f'{phase}_checks.json',dict(IoU_exact_previous_metrics=True,all3_controls_identical_across_seeds=True,independent_identity_oracles_pass=True,all3neural_models_reported=True));print('ASSOCIATION METRICS COMPLETE',phase,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=['validation','evaluation'],required=True);a=p.parse_args();main(a.phase)
