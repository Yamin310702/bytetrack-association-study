"""Strict safety calibration uses only OOF TRACKING on the original training parts."""
import common95 as c,json,csv
p=c.verify();spec=json.loads((c.OUT/'train_plan.json').read_text());r=list(csv.DictReader((c.OUT/'tracking/oof_train/metrics.csv').open()));idx={(x['variant'],x['sequence']):x for x in r};selected={};checks=[]
for seed in spec['seeds']:
 eligible=[]
 for b in spec['bias_grid']:
  method=f'NN_s{seed}_b{b}';safe=True
  for scene in p['scenes']+['COMBINED_SEQ']:
   x=idx[method,scene];base=idx['V82',scene];ok=int(x['FN'])<=int(base['FN']) and int(x['IDSW'])<=int(base['IDSW']) and float(x['IDF1'])>=float(base['IDF1'])-1e-10;safe=safe and ok;checks.append(dict(seed=seed,bias=b,scene=scene,safe=ok,delta_FN=int(x['FN'])-int(base['FN']),delta_IDSW=int(x['IDSW'])-int(base['IDSW']),delta_IDF1=float(x['IDF1'])-float(base['IDF1'])))
  x=idx[method,'COMBINED_SEQ'];base=idx['V82','COMBINED_SEQ']
  if safe and int(x['IDSW'])<int(base['IDSW']):eligible.append((int(x['IDSW']),-float(x['IDF1']),int(x['FN']),-b,b))
 chosen=min(eligible) if eligible else None;selected[str(seed)]=dict(bias=chosen[-1] if chosen else None,enabled=chosen is not None,reason='TRAIN OOF safety passes on every scene with strict combined IDSW improvement.' if chosen else 'No OOF candidate reduces IDSW while preserving FN/IDF1 in every training scene. No-change safety fallback.')
c.save(c.OUT/'selection.json',selected);c.save(c.OUT/'selection_checks.json',checks);c.save(c.OUT/'selection_lock.json',dict(sha256=c.sha(c.OUT/'selection.json'),before_any_internal_replay_or_metrics=True,OOF_metric_sha256=c.sha(c.OUT/'tracking/oof_train/metrics.csv')));print(json.dumps(selected,indent=2));c.verify()
