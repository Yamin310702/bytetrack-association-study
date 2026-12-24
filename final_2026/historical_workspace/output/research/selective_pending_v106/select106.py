import common106 as c,csv,json
p=c.verify();assert not (c.OUT/'selection.json').exists();rows=list(csv.DictReader((c.OUT/'tracking/oof/metrics.csv').open()));by={(r['sequence'],r['variant']):r for r in rows};selection={};allchecks=[]
for s in p['seeds']:
 eligible=[]
 for tau in [0,.5,1]:
  for bias in [0,1,2,4]:
   checks=[]
   for seq in p['scenes']+['COMBINED_SEQ']:
    b=by[seq,f'V95_s{s}'];a=by[seq,f'new_s{s}_t{tau}_b{bias}'];d={k:float(a[k])-float(b[k]) for k in ['FN','IDSW','IDF1','HOTA']};checks.append(dict(seed=s,tau=tau,bias=bias,sequence=seq,delta=d,pass_safety=d['FN']<=0 and d['IDSW']<=0 and d['IDF1']>=-1e-10))
   allchecks.extend(checks)
   if all(r['pass_safety'] for r in checks) and checks[-1]['delta']['IDSW']<0:
    r=by['COMBINED_SEQ',f'new_s{s}_t{tau}_b{bias}'];eligible.append((float(r['IDSW']),-float(r['IDF1']),float(r['FN']),tau,-bias,bias))
 chosen=min(eligible) if eligible else None;selection[str(s)]=dict(enabled=chosen is not None,tau=chosen[3] if chosen else None,bias=chosen[-1] if chosen else None,delay=1,fallback='same-seed frozen V95',training_only=True)
c.save(c.OUT/'selection.json',selection);c.save(c.OUT/'selection_checks.json',allchecks);c.save(c.OUT/'selection_lock.json',dict(sha256=c.sha(c.OUT/'selection.json'),models_sha256=p['models_lock_sha256'],OOF_metrics_sha256=c.sha(c.OUT/'tracking/oof/metrics.csv'),before_selective_external=True));print(json.dumps(selection,indent=2));c.verify()
