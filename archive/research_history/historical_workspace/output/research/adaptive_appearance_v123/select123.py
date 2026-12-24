import common123 as c
import csv,json
def read(path):
 with path.open() as h:return list(csv.DictReader(h))
def main():
 p=c.verify();assert (c.OUT/'evaluation_complete.json').exists();assert not (c.OUT/'selection.json').exists();rr=read(c.OUT/'tracking/train/metrics.csv');ix={(r['variant'],r['sequence']):r for r in rr};deltas=[];checks=[];passing=[]
 for arm in p['configs']:
  good=True;minimum=float('inf')
  for s in p['seeds']:
   for seq in p['scenes']+['COMBINED_SEQ']:
    b=ix[f'control_s{s}',seq];n=ix[f'{arm}_s{s}',seq];d={k:float(n[k])-float(b[k]) for k in ['FN','FP','IDSW','IDF1','HOTA','Frag']};ok=d['FN']<=0 and d['IDSW']<=0 and d['IDF1']>=-1e-12;good&=ok;minimum=min(minimum,d['IDF1']);deltas.append(dict(arm=arm,seed=s,sequence=seq,**{f'delta_{k}':v for k,v in d.items()},safety_pass=ok))
  b=ix[f'control_s{p["primary_seed"]}','COMBINED_SEQ'];n=ix[f'{arm}_s{p["primary_seed"]}','COMBINED_SEQ'];strict=int(n['IDSW'])<int(b['IDSW']);eligible=arm in p['eligible'];accepted=eligible and good and strict
  checks.append(dict(arm=arm,eligible=eligible,all_scene_seed_safety_pass=good,strict_primary_IDSW_improvement=strict,accepted=accepted,primary_IDSW=int(n['IDSW']),minimum_IDF1_delta=minimum))
  if accepted:passing.append((int(n['IDSW']),-minimum,p['configs'][arm]['tau'],arm))
 chosen=sorted(passing)[0][-1] if passing else None
 sel=dict(selected_arm=chosen,selected_config=p['configs'][chosen] if chosen else None,retain='training-only adaptive candidate; independent validation still required' if chosen else 'V95',checks=checks,metrics_sha256=c.sha(c.OUT/'tracking/train/metrics.csv'),no_external_tuning=True,all_settings_reported=True)
 c.save(c.OUT/'selection.json',sel);c.save(c.OUT/'selection_lock.json',dict(sha256=c.sha(c.OUT/'selection.json')));c.write(c.OUT/'deltas.csv',deltas)
 stats=read(c.OUT/'weighting_stage_stats.csv');summary=[]
 for arm in p['configs']:
  for stage in ['high','low','recovery']:
   z=[r for r in stats if r['arm']==arm and r['stage']==stage];valid=sum(int(r['valid_edges']) for r in z)
   summary.append(dict(arm=arm,stage=stage,stage_calls=len(z),valid_edges=valid,mean_weight=sum(float(r['weight_sum']) for r in z)/valid if valid else None,changed_stage_decisions=sum(int(r['removed_pairs'])+int(r['added_pairs'])>0 for r in z),**{k:sum(int(r[k]) for r in z) for k in ['modified_edges','low_weight_edges','baseline_rejected_now_positive','selected_now_positive_edges','removed_pairs','added_pairs']}))
 c.write(c.OUT/'weighting_summary.csv',summary);c.save(c.OUT/'decision_summary.json',dict(selection=sel,weighting=summary));print(json.dumps(sel,indent=2))
if __name__=='__main__':main()
