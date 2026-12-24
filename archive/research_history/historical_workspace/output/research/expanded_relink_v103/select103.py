import common103 as c,json,csv
p=c.verify();assert not (c.OUT/'selection.json').exists();rows=list(csv.DictReader((c.OUT/'tracking/oof/metrics.csv').open()));by={(r['variant'],r['sequence']):r for r in rows};out={};allchecks=[]
for s in p['seeds']:
 eligible=[]
 for bias in p['training']['bias_grid']:
  checks=[]
  for seq in p['scenes']+['COMBINED_SEQ']:
   a=by[f'new_s{s}_b{bias}',seq];b=by[f'V95_s{s}',seq];delta={k:float(a[k])-float(b[k]) for k in ['FN','IDSW','IDF1','HOTA']};checks.append(dict(seed=s,bias=bias,sequence=seq,delta=delta,pass_safety=delta['FN']<=0 and delta['IDSW']<=0 and delta['IDF1']>=-1e-10))
  allchecks.extend(checks)
  if all(x['pass_safety'] for x in checks) and checks[-1]['delta']['IDSW']<0:
   r=by[f'new_s{s}_b{bias}','COMBINED_SEQ'];eligible.append((float(r['IDSW']),-float(r['IDF1']),float(r['FN']),-bias,bias))
 chosen=min(eligible) if eligible else None;out[str(s)]=dict(enabled=chosen is not None,bias=chosen[-1] if chosen else None,fallback='same-seed frozen V95',training_only=True)
c.save(c.OUT/'selection.json',out);c.save(c.OUT/'selection_checks.json',allchecks);c.save(c.OUT/'selection_lock.json',dict(sha256=c.sha(c.OUT/'selection.json'),model_lock_sha256=c.sha(c.OUT/'model_lock.json'),OOF_metrics_sha256=c.sha(c.OUT/'tracking/oof/metrics.csv'),before_external=True));print(json.dumps(out,indent=2));c.verify()
