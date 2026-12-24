"""Secondary descriptive all25 evaluation, never average batch metrics."""
from pathlib import Path
import json,hashlib,importlib.util,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'results/all25';OUT.mkdir(parents=True,exist_ok=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 assert (HERE/'results/evaluation_checks.json').exists();roots=[ROOT/'independent_dancetrack_v32',ROOT/'independent_dancetrack_v34',HERE];sequences=[];provenance=[];entries=json.loads((HERE/'results/methods.json').read_text())
 for batch in roots:
  ready=json.loads((batch/'results/readiness.json').read_text());plan=json.loads((batch/'results/holdout_plan.json').read_text())
  for seq in ready['sequences']:
   sequences.append(seq);name=seq['sequence'];dest=OUT/'dataset/val'/name;dest.parent.mkdir(parents=True,exist_ok=True)
   if not dest.exists():dest.symlink_to(Path(plan['local_dataset_root'])/'val'/name,target_is_directory=True)
   for e in entries:
    source=batch/'results/trackers'/e['method']/'data'/f'{name}.txt'
    if batch==roots[0] and e['method']=='Appearance_only':source=batch/'appearance_control/results/trackers/Appearance_only/data'/f'{name}.txt'
    meta=json.loads(source.with_suffix('.json').read_text());assert sha(source)==meta['prediction_sha256'];target=OUT/'trackers'/e['method']/'data'/source.name;target.parent.mkdir(parents=True,exist_ok=True)
    for src,dst in [(source,target),(source.with_suffix('.json'),target.with_suffix('.json'))]:
     if not dst.exists():dst.symlink_to(src.resolve())
    provenance.append(dict(sequence=name,method=e['method'],prediction_sha256=sha(source),source=str(source.resolve())))
 assert len(sequences)==25 and len({s['sequence'] for s in sequences})==25 and len(provenance)==200
 plan=dict(local_dataset_root=str(OUT/'dataset'),selected_sequences=sorted(s['sequence'] for s in sequences),evaluation_role='Secondary full25publicvalidation descriptive pooled analysis;previous6alreadyknown;first3Appearanceposthoc;not hidden test or pristine25sequence confirmation',training=False,tuning=False,combine='TrackEvalcombine_sequences on all25rawsequence statistics;neveraveragebatchmetrics')
 for name,value in [('holdout_plan.json',plan),('readiness.json',dict(sequences=sorted(sequences,key=lambda x:x['sequence']))),('methods.json',entries),('tracking_complete.json',dict(methods=8,sequences=25)),('provenance.json',provenance)]: (OUT/name).write_text(json.dumps(value,indent=2))
 spec=importlib.util.spec_from_file_location('all25_eval',HERE/'evaluate.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.OUT=OUT;module.main()
 checks=json.loads((OUT/'evaluation_checks.json').read_text());checks['identity_oracle_all200_cases_pass']=checks.pop('identity_oracle_all152_cases_pass');checks['evaluation_role']=plan['evaluation_role'];(OUT/'evaluation_checks.json').write_text(json.dumps(checks,indent=2));print('ALL25 SECONDARY COMPLETE',flush=True)
if __name__=='__main__':main()
