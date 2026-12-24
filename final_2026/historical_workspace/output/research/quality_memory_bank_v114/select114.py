import common114 as c,json,csv
p=c.verify();assert not (c.OUT/'selection.json').exists();rr=list(csv.DictReader((c.OUT/'tracking/train/metrics.csv').open()));ix={(r['variant'],r['sequence']):r for r in rr};checks=[];eligible=[]
for name,cfg in c.CONFIGS.items():
 if name=='unfiltered_k4':continue
 safe=True;mins=[]
 for seed in c.SEEDS:
  for scene in p['training_scenes']+['COMBINED_SEQ']:
   b=ix[f'V95_s{seed}',scene];r=ix[f'{name}_s{seed}',scene];df=int(r['FN'])-int(b['FN']);di=int(r['IDSW'])-int(b['IDSW']);did=float(r['IDF1'])-float(b['IDF1']);ok=df<=0 and di<=0 and did>=-1e-10;safe&=ok;mins.append(did);checks.append(dict(policy=name,seed=seed,scene=scene,delta_FN=df,delta_IDSW=di,delta_IDF1=did,pass_safety=ok))
 primary=ix[f'{name}_s20261203','COMBINED_SEQ'];base=ix['V95_s20261203','COMBINED_SEQ'];strict=int(primary['IDSW'])<int(base['IDSW'])
 if safe and strict:eligible.append((int(primary['IDSW']),-min(mins),cfg['capacity'],cfg['overlap_limit'],name))
chosen=min(eligible)[-1] if eligible else None
sel=dict(enabled=chosen is not None,config=chosen,reason='Training-only OOF all-scene/all-seed safety passes and primary strict combined IDSW reduction.' if chosen else 'No quality bank passes fixed OOF safety + primary strict IDSW improvement. Keep V95; default bank diagnostic is not selected.',raw_diagnostic=p['diagnostic_default'] if chosen is None else chosen)
c.save(c.OUT/'selection_checks.json',checks);c.save(c.OUT/'selection.json',sel);c.save(c.OUT/'selection_lock.json',dict(sha256=c.sha(c.OUT/'selection.json'),training_metric_sha256=c.sha(c.OUT/'tracking/train/metrics.csv'),before_external=True));print(json.dumps(sel,indent=2))
