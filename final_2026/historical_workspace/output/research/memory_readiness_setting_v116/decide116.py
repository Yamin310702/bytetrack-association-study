import common116 as c,json,csv,pickle
p=c.verify();assert (c.OUT/'evaluation_complete.json').exists();assert not(c.OUT/'decision.json').exists();rr=list(csv.DictReader((c.OUT/'tracking/train/metrics.csv').open()));ix={(r['variant'],r['sequence']):r for r in rr};actions=json.loads((c.OUT/'train_actions.json').read_text());labels={(r['scene'],r['frame'],r['new_ID']):r for r in pickle.load((c.parent.OUT/'natural.pkl').open('rb'))};correct=set()
def key(a):return a['scene'],a['frame'],a['new_ID'],a['old_ID']
for a in actions:
 if a['method']!=f'V95_s{p["primary_seed"]}':continue
 r=labels[a['scene'],a['frame'],a['new_ID']];j=r['candidate_IDs'].index(a['old_ID'])
 if r['labels'][j]==1:correct.add(key(a))
checks=[];deltas=[];safe=True
for mode in p['modes']:
 for seed in p['seeds']:
  method=f'{mode}_s{seed}_target_read'
  for scene in p['selection_scenes']+['COMBINED_SEQ']:
   r=ix[method,scene]
   for reference in [f'V95_s{seed}',f'{mode}_s{seed}_original']:
    b=ix[reference,scene];df=int(r['FN'])-int(b['FN']);di=int(r['IDSW'])-int(b['IDSW']);did=float(r['IDF1'])-float(b['IDF1']);dh=float(r['HOTA'])-float(b['HOTA']);ok=df<=0 and di<=0 and did>=-1e-10;deltas.append(dict(mode=mode,seed=seed,scene=scene,reference=reference,delta_FN=df,delta_IDSW=di,delta_IDF1=did,delta_HOTA=dh,safe=ok))
    if mode==p['primary_mode'] and reference.startswith('V95'):safe&=ok;checks.append(deltas[-1])
primary=f'{p["primary_mode"]}_s{p["primary_seed"]}_target_read';keys={key(a) for a in actions if a['method']==primary};preserved=correct<=keys;strict=int(ix[primary,'COMBINED_SEQ']['IDSW'])<int(ix[f'V95_s{p["primary_seed"]}','COMBINED_SEQ']['IDSW']);passed=bool(safe and preserved and strict);decision=dict(enabled=passed,retain='target-read ablation' if passed else 'V95',all_primary_mode_safety_checks=bool(safe),primary_strict_IDSW_improvement=bool(strict),primary_correct_action_count=len(correct),primary_correct_actions_preserved=len(correct&keys),training_only=True,independent_validation=False,retraining=False,reason='Predeclared training criteria pass; no independent claim.' if passed else 'Single setting does not pass all predeclared training safety and strict-IDSW criteria. Retain V95; no further sweep.');c.write(c.OUT/'comparison_deltas.csv',deltas);c.save(c.OUT/'decision_checks.json',checks);c.save(c.OUT/'decision.json',decision);c.save(c.OUT/'decision_lock.json',dict(sha256=c.sha(c.OUT/'decision.json'),metric_sha256=c.sha(c.OUT/'tracking/train/metrics.csv')));print(json.dumps(decision,indent=2))
