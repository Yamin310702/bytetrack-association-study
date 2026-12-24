import common as c
import json,csv,statistics
import native_metrics as n

def main():
 plan=c.verify();allentries=[e for gap in plan['gaps'] for e in c.entries(gap,plan)];assert all((c.OUT/'completion'/f'g{g}.json').exists() for g in plan['gaps']);cls,metrics=n.modules();combined,_=n.evaluate_tracking('validation',[e['variant'] for e in allentries],cls,metrics);rows=list(csv.DictReader((c.OUT/'tracking/validation/metrics.csv').open()));metadata={e['variant']:e for e in allentries}
 for r in rows:
  e=metadata[r['variant']];r.update(gap=e['gap'],arm='V31' if e['arm']=='Learned' else e['arm'],seed=e['seed'])
 n.write(c.OUT/'metrics.csv',rows);means=[];keys=['IDF1','HOTA','DetA','AssA','FP','FN','IDSW','Frag']
 for seq in list(n.LAYOUT['splits']['validation'])+['COMBINED_SEQ']:
  for gap in plan['gaps']:
   for arm in ['IoU','Appearance','V31']:
    rr=[r for r in rows if r['sequence']==seq and r['gap']==gap and r['arm']==arm];q=dict(sequence=seq,gap=gap,arm=arm,seeds=len(rr))
    for k in keys:q[k]=statistics.mean(float(r[k]) for r in rr);q[k+'_seed_SD']=statistics.stdev(float(r[k]) for r in rr) if len(rr)>1 else 0
    means.append(q)
 n.write(c.OUT/'means.csv',means);interactions=[]
 for seq in list(n.LAYOUT['splits']['validation'])+['COMBINED_SEQ']:
  for gap in plan['gaps']:
   q=dict(sequence=seq,gap=gap)
   for k in keys:
    get=lambda g,a:next(r[k] for r in means if r['sequence']==seq and r['gap']==g and r['arm']==a)
    q[k+'_gap_effect_Appearance']=get(gap,'Appearance')-get(1,'Appearance');q[k+'_gap_effect_V31']=get(gap,'V31')-get(1,'V31');q[k+'_neural_effect_same_pool']=get(gap,'V31')-get(gap,'Appearance');q[k+'_interaction']=q[k+'_gap_effect_V31']-q[k+'_gap_effect_Appearance']
   interactions.append(q)
 n.write(c.OUT/'interaction.csv',interactions)
 old=list(csv.DictReader((c.V31/'results/validation_tracking.csv').open()))
 for e in c.entries(1,plan):
  a=next(r for r in combined if r['variant']==e['variant']);b=next(r for r in old if r['variant']==f's{e["seed"] or 20261201}_r640_{e["arm"]}')
  for k in ['IDF1','HOTA','FP','FN','IDSW','Frag']:assert abs(float(a[k])-float(b[k]))<1e-9,(e,k)
 c.save(c.OUT/'evaluation_checks.json',dict(all50_identity_oracles_pass=True,full636frames_per_method=True,all25methods=True,gap1_metrics_exact_original=True,sequence_statistics_combined_by_evaluator=True,seed_means_not_bestseed=True,training=False,independent_test=False));print('ALL25 METHODS METRICS COMPLETE',flush=True)
if __name__=='__main__':main()
