import common115 as c,json,csv,pickle
p=c.verify();assert not(c.OUT/'selection.json').exists();rr=list(csv.DictReader((c.OUT/'tracking/train/metrics.csv').open()));ix={(r['variant'],r['sequence']):r for r in rr};actions=json.loads((c.OUT/'train_actions.json').read_text());natural=pickle.load((c.OUT/'natural.pkl').open('rb'));labels={(r['scene'],r['frame'],r['new_ID']):r for r in natural};correct=set()
for a in actions:
 if a['method']!='V95_s20261203':continue
 r=labels[a['scene'],a['frame'],a['new_ID']];j=r['candidate_IDs'].index(a['old_ID'])
 if r['labels'][j]==1:correct.add((a['scene'],a['frame'],a['new_ID'],a['old_ID']))
checks=[];eligible=[]
for mode in p['modes']:
 for strength in [.25,.5,1.]:
  safe=True;deltas=[]
  for seed in p['seeds']:
   method=f'{mode}_s{seed}_a{int(strength*100):03d}'
   for scene in p['selection_scenes']+['COMBINED_SEQ']:
    r=ix[method,scene];b=ix[f'V95_s{seed}',scene];df=int(r['FN'])-int(b['FN']);di=int(r['IDSW'])-int(b['IDSW']);did=float(r['IDF1'])-float(b['IDF1']);ok=df<=0 and di<=0 and did>=-1e-10;safe&=ok;deltas.append(did);checks.append(dict(mode=mode,strength=strength,seed=seed,scene=scene,delta_FN=df,delta_IDSW=di,delta_IDF1=did,safe=ok))
  keys={(a['scene'],a['frame'],a['new_ID'],a['old_ID']) for a in actions if a['method']==f'{mode}_s20261203_a{int(strength*100):03d}'};preserved=correct<=keys;primary=ix[f'{mode}_s20261203_a{int(strength*100):03d}','COMBINED_SEQ'];base=ix['V95_s20261203','COMBINED_SEQ'];strict=int(primary['IDSW'])<int(base['IDSW'])
  if safe and preserved and strict:eligible.append((int(primary['IDSW']),-min(deltas),strength,mode))
best=min(eligible) if eligible else None;sel=dict(enabled=best is not None,mode=best[-1] if best else None,strength=best[-2] if best else 0,reason='All training safety and correct-prior preservation criteria pass.' if best else 'No learned memory model passes training safety + strict primary IDSW improvement; retain V95.',primary_correct_action_count=len(correct));c.save(c.OUT/'selection_checks.json',checks);c.save(c.OUT/'selection.json',sel);c.save(c.OUT/'selection_lock.json',dict(sha256=c.sha(c.OUT/'selection.json'),training_metric_sha256=c.sha(c.OUT/'tracking/train/metrics.csv'),before_external=True));print(json.dumps(sel,indent=2))
