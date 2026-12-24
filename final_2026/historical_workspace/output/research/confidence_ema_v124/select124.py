import common124 as c
import csv,json
def read(path):
 with path.open() as h:return list(csv.DictReader(h))
def main():
 p=c.verify();assert (c.OUT/'evaluation_complete.json').exists();assert not (c.OUT/'selection.json').exists();rows=read(c.OUT/'tracking/train/metrics.csv');ix={(r['variant'],r['sequence']):r for r in rows};deltas=[];checks=[];passing=[]
 for arm in p['configs']:
  good=True;minimum=float('inf')
  for seed in p['seeds']:
   for seq in p['scenes']+['COMBINED_SEQ']:
    b=ix[f'control_s{seed}',seq];n=ix[f'{arm}_s{seed}',seq];d={k:float(n[k])-float(b[k]) for k in ['FN','FP','IDSW','IDF1','HOTA','Frag']};ok=d['FN']<=0 and d['IDSW']<=0 and d['IDF1']>=-1e-12;good&=ok;minimum=min(minimum,d['IDF1']);deltas.append(dict(arm=arm,seed=seed,sequence=seq,**{f'delta_{k}':v for k,v in d.items()},safety_pass=ok))
  b=ix[f'control_s{p["primary_seed"]}','COMBINED_SEQ'];n=ix[f'{arm}_s{p["primary_seed"]}','COMBINED_SEQ'];strict=int(n['IDSW'])<int(b['IDSW']);accepted=arm in p['eligible'] and good and strict;checks.append(dict(arm=arm,eligible=arm in p['eligible'],all_scene_seed_safety=good,strict_primary_IDSW_improvement=strict,accepted=accepted,primary_IDSW=int(n['IDSW']),minimum_IDF1_delta=minimum))
  if accepted:passing.append((int(n['IDSW']),-minimum,p['eligible'].index(arm),arm))
 chosen=sorted(passing)[0][-1] if passing else None
 sel=dict(selected_arm=chosen,selected_config=p['configs'][chosen] if chosen else None,retain='training-only EMA candidate; separate frozen validation still needed' if chosen else 'V95',checks=checks,metrics_sha256=c.sha(c.OUT/'tracking/train/metrics.csv'),no_external_tuning=True,all_settings_reported=True)
 c.save(c.OUT/'selection.json',sel);c.save(c.OUT/'selection_lock.json',dict(sha256=c.sha(c.OUT/'selection.json')));c.write(c.OUT/'deltas.csv',deltas)
 ev=read(c.OUT/'EMA_events.csv');summary=[]
 for arm in p['configs']:
  rr=[r for r in ev if r['arm']==arm];writes=[r for r in rr if r['kind']=='weighted_update'];betas=[float(r['beta']) for r in writes]
  assert all(r['kind']=='no_EMA_write' for r in rr if r['stage'] in ['low','recovery'])
  summary.append(dict(arm=arm,observed_events=len(rr),existing_EMA_updates=len(writes),first_sample_initializations=sum(r['kind']=='first_sample_initialization' for r in rr),low_recovery_events_not_written=sum(r['stage'] in ['low','recovery'] for r in rr),mean_beta=sum(betas)/len(betas) if betas else None,beta_below_0025=sum(b<.025 for b in betas),beta_zero=sum(b==0 for b in betas),overlap_above_030=sum(float(r['overlap_fraction'])>.3 for r in writes),confidence_trust_below_05=sum(float(r['confidence_trust'])<.5 for r in writes)))
 c.write(c.OUT/'EMA_summary.csv',summary);c.save(c.OUT/'decision_summary.json',dict(selection=sel,EMA=summary));print(json.dumps(sel,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
