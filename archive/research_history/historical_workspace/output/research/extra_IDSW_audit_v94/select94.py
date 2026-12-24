"""Select once on TRAIN parts; never reads internal metrics/GT examples."""
import common94 as c,json,csv
p=c.verify();policy=json.loads((c.OUT/'pilot_plan.json').read_text());r=list(csv.DictReader((c.OUT/'tracking/train/metrics.csv').open()));idx={(x['variant'],x['sequence']):x for x in r};valid=[];checks=[]
for cosine in policy['cosine_candidates']:
 method=f'stitch_c{int(cosine*100)}';safe=True
 for scene in p['scenes']+['COMBINED_SEQ']:
  b=idx['V82',scene];x=idx[method,scene];ok=int(x['FN'])<=int(b['FN']) and float(x['IDF1'])>=float(b['IDF1'])-1e-10 and int(x['IDSW'])<=int(b['IDSW']);safe=safe and ok;checks.append(dict(method=method,scene=scene,safe=ok,delta_FN=int(x['FN'])-int(b['FN']),delta_IDSW=int(x['IDSW'])-int(b['IDSW']),delta_IDF1=float(x['IDF1'])-float(b['IDF1'])))
 x=idx[method,'COMBINED_SEQ'];b=idx['V82','COMBINED_SEQ']
 if safe and int(x['IDSW'])<int(b['IDSW']):valid.append((int(x['IDSW']),-float(x['IDF1']),int(x['FN']),-cosine,method,cosine))
best=min(valid) if valid else None;sel=dict(selected_method=best[-2] if best else 'V82',selected_cosine=best[-1] if best else None,reason='Lowest TRAIN IDSW among candidates passing FN/IDF1/IDSW safety on every scene and combined; conservative tie break.' if best else 'No TRAIN candidate reduced IDSW while preserving per-scene FN and IDF1. Identity/no-change fallback.',before_internal_replay_and_metrics=True,train_metrics_sha256=c.sha(c.OUT/'tracking/train/metrics.csv'),pilot_plan_sha256=c.sha(c.OUT/'pilot_plan.json'),policy_sha256=c.sha(c.H/'pilot94.py'),all_training_checks=checks);c.save(c.OUT/'selection.json',sel);c.save(c.OUT/'selection_lock.json',dict(sha256=c.sha(c.OUT/'selection.json'),before_internal_replay=True));print(json.dumps(sel,indent=2))
