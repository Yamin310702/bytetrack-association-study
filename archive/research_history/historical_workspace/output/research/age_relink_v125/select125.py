import common125 as c
import json,csv
def main():
 p=c.verify();assert (c.OUT/'evaluation_complete.json').exists();assert not (c.OUT/'selection.json').exists()
 with (c.OUT/'tracking/train/metrics.csv').open() as h:rows=list(csv.DictReader(h))
 ix={(r['variant'],r['sequence']):r for r in rows};deltas=[];checks=[];passing=[]
 for arm in p['configs']:
  good=True;minimum=float('inf')
  for seed in p['seeds']:
   for seq in p['scenes']+['COMBINED_SEQ']:
    b=ix[f'control_s{seed}',seq];n=ix[f'{arm}_s{seed}',seq];d={k:float(n[k])-float(b[k]) for k in ['FN','FP','IDSW','IDF1','HOTA','Frag']};ok=d['FN']<=0 and d['IDSW']<=0 and d['IDF1']>=-1e-12;good&=ok;minimum=min(minimum,d['IDF1']);deltas.append(dict(arm=arm,seed=seed,sequence=seq,**{f'delta_{k}':v for k,v in d.items()},safety_pass=ok))
  b=ix[f'control_s{p["primary_seed"]}','COMBINED_SEQ'];n=ix[f'{arm}_s{p["primary_seed"]}','COMBINED_SEQ'];strict=int(n['IDSW'])<int(b['IDSW']);accepted=arm in p['eligible'] and good and strict;checks.append(dict(arm=arm,eligible=arm in p['eligible'],all_scene_seed_safety=good,strict_primary_IDSW_improvement=strict,accepted=accepted,primary_IDSW=int(n['IDSW']),minimum_IDF1_delta=minimum))
  if accepted:passing.append((int(n['IDSW']),-minimum,-p['configs'][arm]['slope'],arm))
 chosen=sorted(passing)[0][-1] if passing else None;sel=dict(selected_arm=chosen,selected_config=p['configs'][chosen] if chosen else None,retain='training-only candidate; further frozen validation needed' if chosen else 'V95',checks=checks,metrics_sha256=c.sha(c.OUT/'tracking/train/metrics.csv'),no_external_tuning=True)
 c.save(c.OUT/'selection.json',sel);c.save(c.OUT/'selection_lock.json',dict(sha256=c.sha(c.OUT/'selection.json')));c.write(c.OUT/'deltas.csv',deltas);print(json.dumps(sel,indent=2))
if __name__=='__main__':main()
