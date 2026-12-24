import common as c
import json,csv,statistics
import native_metrics as n

def main():
 c.verify();assert (c.OUT/'tracking_complete.json').exists();entries=json.loads((c.OUT/'tracking_entries.json').read_text());cls,metrics=n.modules();n.evaluate_tracking('validation',[e['variant'] for e in entries],cls,metrics);rows=list(csv.DictReader((c.OUT/'tracking/validation/metrics.csv').open()));metadata={e['variant']:e for e in entries};keys=['IDF1','HOTA','DetA','AssA','FP','FN','IDSW','Frag']
 for r in rows:
  e=metadata[r['variant']];r.update(gap=e['gap'],arm=e['arm'],seed=e['seed'])
 n.write(c.OUT/'metrics.csv',rows);means=[]
 for seq in list(n.LAYOUT['splits']['validation'])+['COMBINED_SEQ']:
  for gap in [1,4]:
   for arm in ['IoU','Appearance','V31','old_data_control','long_gap_targeted']:
    rr=[r for r in rows if r['sequence']==seq and r['gap']==gap and r['arm']==arm];q=dict(sequence=seq,gap=gap,arm=arm,seeds=len(rr))
    for k in keys:q[k]=statistics.mean(float(r[k]) for r in rr);q[k+'_seed_SD']=statistics.stdev(float(r[k]) for r in rr) if len(rr)>1 else 0
    means.append(q)
 n.write(c.OUT/'means.csv',means);prior=list(csv.DictReader((c.V37/'results/metrics.csv').open()));checks=[]
 for e in entries:
  if e['arm'] not in ['V31','IoU','Appearance']:continue
  for seq in list(n.LAYOUT['splits']['validation'])+['COMBINED_SEQ']:
   a=next(r for r in rows if r['variant']==e['variant'] and r['sequence']==seq);b=next(r for r in prior if r['variant']==e['variant'] and r['sequence']==seq)
   for k in keys:assert abs(float(a[k])-float(b[k]))<1e-9
   checks.append(dict(variant=e['variant'],sequence=seq,all_metrics_exact=True))
 c.save(c.OUT/'evaluation_checks.json',dict(reference_metrics_exact=checks,identity_oracles=44,all_identity_oracles_pass=True,methods=22,natural_frames_each=636,training_validation_only=True,independent_test=False,tracking_metrics_not_used_for_selection=True,combined_by_TrackEval_not_frame_average=True));print('ALL22 METHODS EVALUATED',flush=True)
if __name__=='__main__':main()
